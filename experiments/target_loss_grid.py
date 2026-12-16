"""
Bits per byte (BPB) of every grid checkpoint on SFT-style math and code text.

The target texts are the held-out validation splits of three SFT sources, built by
scripts/prepare_data.py and read as plain text (we only measure on them, never train on them):
    gsm8k, tinygsm  -> math
    mbpp            -> code

Results go to a CSV with one row per (run, checkpoint step). Checkpoints that are already in
the CSV are skipped, so after an interruption the same command continues where it stopped.

    python -m experiments.target_loss_grid --prefix grid_v3_ --out ~/cs433-results/sft/grid_v3_sft_bpb.csv
"""

import os
import re
import csv
import json
import math
import argparse

import torch

from nanochat.common import get_base_dir, autodetect_device_type
from nanochat.checkpoint_manager import build_model
from nanochat.tokenizer import get_tokenizer, get_token_bytes

parser = argparse.ArgumentParser(description="SFT-text BPB of every checkpoint of a grid")
parser.add_argument("--prefix", required=True, help="evaluate base_checkpoints/<prefix>*, e.g. grid_v3_")
parser.add_argument("--out", required=True, help="output CSV path")
parser.add_argument("--max-docs", type=int, default=500, help="target documents per source")
args = parser.parse_args()

TARGETS = ["gsm8k", "tinygsm", "mbpp"]           # SFT sources whose validation text is scored
SOURCES = ["fineweb", "finemath", "codeparrot"]  # pretraining sources of the mixture
MAX_LEN = 1024                                   # context length of the grid models
BATCH_SIZE = 16                                  # documents per forward pass (memory only, not the result)

base_dir = get_base_dir()
device = torch.device(autodetect_device_type())
tokenizer = get_tokenizer()
token_bytes = get_token_bytes(device=device)  # bytes per token id, 0 for special tokens


# -----------------------------------------------------------------------------
# target text

def message_text(content):
    """Text of one chat message. GSM8K splits its calculator steps into parts; they are
    put back in the original <<expression=result>> notation."""
    if isinstance(content, str):
        return content
    pieces = []
    for part in content:
        if part["type"] == "python":
            pieces.append("<<" + part["text"])
        elif part["type"] == "python_output":
            pieces.append("=" + part["text"] + ">>")
        else:
            pieces.append(part["text"])
    return "".join(pieces)


def load_target_docs(name):
    """The first max_docs validation conversations of an SFT source, each as one plain-text document."""
    path = os.path.join(base_dir, "data", "sft", name, "val.jsonl")
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            conversation = json.loads(line)
            docs.append("\n\n".join(message_text(m["content"]) for m in conversation["messages"]))
            if len(docs) == args.max_docs:
                break
    return docs


# -----------------------------------------------------------------------------
# metric

@torch.no_grad()
def bits_per_byte(model, docs):
    """Total loss over all target tokens (in bits) divided by their total bytes.
    Each document is scored on its own, from a BOS token, cut at MAX_LEN tokens.
    Padding and special tokens have 0 bytes and are not counted."""
    bos = tokenizer.get_bos_token_id()
    sequences = [ids[:MAX_LEN + 1] for ids in tokenizer.encode(docs, prepend=bos)]
    total_nats, total_bytes = 0.0, 0
    for start in range(0, len(sequences), BATCH_SIZE):
        batch = sequences[start:start + BATCH_SIZE]
        length = max(len(s) for s in batch) - 1

        # inputs padded with token 0, targets padded with -1 (ignored by the loss)
        inputs = torch.zeros(len(batch), length, dtype=torch.long)
        targets = torch.full((len(batch), length), -1, dtype=torch.long)
        for row, seq in enumerate(batch):
            inputs[row, :len(seq) - 1] = torch.tensor(seq[:-1])
            targets[row, :len(seq) - 1] = torch.tensor(seq[1:])
        inputs, targets = inputs.to(device), targets.to(device)

        loss_per_token = model(inputs, targets, loss_reduction="none").view(-1)  # in nats
        targets = targets.view(-1)
        bytes_per_token = token_bytes[targets.clamp(min=0)] * (targets >= 0)
        total_nats += (loss_per_token * (bytes_per_token > 0)).sum().item()
        total_bytes += bytes_per_token.sum().item()
    return total_nats / (math.log(2) * total_bytes)


# -----------------------------------------------------------------------------
# output CSV

def load_finished_rows(path):
    """Rows already in the output CSV (empty list if there is none yet)."""
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save_rows(path, rows):
    """Write all rows to a temporary file, then swap it in: the CSV is never left half-written."""
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def checkpoint_steps(run_dir):
    """Steps of the model_<step>.pt files in a run folder, in increasing order."""
    steps = []
    for filename in os.listdir(run_dir):
        match = re.match(r"model_(\d+)\.pt$", filename)
        if match:
            steps.append(int(match.group(1)))
    return sorted(steps)


# -----------------------------------------------------------------------------
# evaluate every checkpoint that is not in the CSV yet

target_docs = {name: load_target_docs(name) for name in TARGETS}
print("target documents:", {name: len(docs) for name, docs in target_docs.items()})

rows = load_finished_rows(args.out)
finished = {(r["run"], int(r["step"])) for r in rows}
if rows:
    print(f"found {len(rows)} rows in {args.out}, skipping them")

checkpoints_root = os.path.join(base_dir, "base_checkpoints")
runs = sorted(d for d in os.listdir(checkpoints_root) if d.startswith(args.prefix))
assert runs, f"No checkpoint folders {args.prefix}* in {checkpoints_root}"

for run in runs:
    run_dir = os.path.join(checkpoints_root, run)
    for step in checkpoint_steps(run_dir):
        if (run, step) in finished:
            continue

        model, _, meta = build_model(run_dir, step, device, phase="eval")
        counts = model.num_scaling_params()
        row = {
            "run": run,
            "depth": meta["model_config"]["n_layer"],
            "step": step,
            "N": counts["transformer_matrices"] + counts["lm_head"],
            "D": step * meta["total_batch_size"],
        }
        for source in SOURCES:
            row[f"h_{source}"] = meta["mixture"].get(source, 0.0)
        for name, docs in target_docs.items():
            row[f"bpb_{name}"] = bits_per_byte(model, docs)
        row["bpb_target"] = sum(row[f"bpb_{name}"] for name in TARGETS) / len(TARGETS)
        del model

        rows.append(row)
        save_rows(args.out, rows)
        print(row)

print(f"{len(rows)} rows in {args.out}")
