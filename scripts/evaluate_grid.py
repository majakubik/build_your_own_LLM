"""
Held-out bits per byte (BPB) of every checkpoint of the mixture scaling-law grid,
measured separately on FineMath and on CodeParrot.

Each source's validation split is tokenized once and packed into fixed rows of --seq-len tokens.
Every checkpoint is evaluated on exactly the same rows, so the numbers are comparable across
model sizes, mixtures and steps. Results go to a CSV with one row per (run, checkpoint step);
a rerun skips the rows that are already in the file.

python -m scripts.evaluate_grid --tag-prefix grid_v1
"""

import os
import csv
import time
import argparse

import torch
import pyarrow.parquet as pq

from nanochat.common import compute_init, compute_cleanup, autodetect_device_type, get_base_dir, print0
from nanochat.tokenizer import get_tokenizer, get_token_bytes
from nanochat.dataset import list_parquet_files
from nanochat.checkpoint_manager import build_model
from nanochat.loss_eval import evaluate_bpb

# command-line options
parser = argparse.ArgumentParser(description="Held-out math and code BPB for every checkpoint of a grid")
# which runs to evaluate
parser.add_argument("--tag-prefix", type=str, default="grid_v1", help="evaluate base_checkpoints/<prefix>_*")
# which validation sets to use
parser.add_argument("--sources", type=str, default="finemath,codeparrot", help="validation sources, one BPB column each") 
# controls GPU memory use
parser.add_argument("--batch-size", type=int, default=32, help="rows per forward pass (memory only, not the result)")
# sequence length must equal the models' context length
parser.add_argument("--seq-len", type=int, default=1024, help="tokens per row (the models' context length)")
parser.add_argument("--output", type=str, default=None, help="CSV path (default: $NANOCHAT_BASE_DIR/results/<prefix>_bpb.csv)")
args = parser.parse_args()

device_type = autodetect_device_type()
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
assert ddp_world_size == 1, "run this on a single GPU (python -m, not torchrun)"

tokenizer = get_tokenizer()
token_bytes = get_token_bytes(device=device)
bos = tokenizer.get_bos_token_id()
sources = [s.strip() for s in args.sources.split(",") if s.strip()]

# -----------------------------------------------------------------------------

# reads all documents of the source's held-out validation split
def build_val_batches(name):
    texts = []
    for path in list_parquet_files(name, "val"):
        texts.extend(pq.read_table(path, columns=["text"]).column("text").to_pylist())
    assert texts, f"No validation files for source '{name}'"

    stream = []
    # tokenizes every document with a BOS token in front 
    # joins them into one long list of tokens
    for tokens in tokenizer.encode(texts, prepend=bos, num_threads=8):
        stream.extend(tokens)
    
    # cuts the stream into rows of 1,025 tokens
    # one extra token is the one the LLM is vealuated on
    row_len = args.seq_len + 1
    n_rows = len(stream) // row_len
    data = torch.tensor(stream[:n_rows * row_len], dtype=torch.long).view(n_rows, row_len)
    batches = []

    # groups the rows into batches of 32 and moves them to the GPU
    for i in range(0, n_rows, args.batch_size):
        chunk = data[i:i + args.batch_size].to(device)
        batches.append((chunk[:, :-1].contiguous(), chunk[:, 1:].contiguous()))
    print0(f"[{name}] {len(texts):,} documents -> {n_rows:,} rows x {args.seq_len:,} tokens "
           f"= {n_rows * args.seq_len:,} tokens in {len(batches)} batches")
    return batches

val_batches = {name: build_val_batches(name) for name in sources}

# -----------------------------------------------------------------------------

# output CSV (append, skip rows already done)
base_dir = get_base_dir()
checkpoints_root = os.path.join(base_dir, "base_checkpoints")
output = args.output or os.path.join(base_dir, "results", f"{args.tag_prefix}_bpb.csv")
os.makedirs(os.path.dirname(output), exist_ok=True)
columns = ["model_tag", "depth", "width", "N", "h_web", "h_math", "h_code", "step", "tokens_seen"] + [f"{name}_bpb" for name in sources]

done = set()
if os.path.exists(output):
    with open(output, newline="") as f:
        for r in csv.DictReader(f):
            done.add((r["model_tag"], int(r["step"])))
    print0(f"Found {len(done)} rows already in {output}, skipping them")

# lists the run folders in base_checkpoints/ whose name start with the tag of the run
tags = sorted(d for d in os.listdir(checkpoints_root) if d.startswith(args.tag_prefix + "_"))
assert tags, f"No checkpoint folders {args.tag_prefix}_* in {checkpoints_root}"
print0(f"{len(tags)} runs to evaluate, writing to {output}")

# -----------------------------------------------------------------------------

# evaluate every saved step of every run
write_header = not os.path.exists(output)
with open(output, "a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    if write_header:
        writer.writeheader()
    for tag in tags:
        checkpoint_dir = os.path.join(checkpoints_root, tag)
        steps = sorted(int(fn[len("model_"):-len(".pt")]) for fn in os.listdir(checkpoint_dir)
                       if fn.startswith("model_") and fn.endswith(".pt"))
        for step in steps:
            if (tag, step) in done:
                continue
            t0 = time.time()
            model, _, meta = build_model(checkpoint_dir, step, device, phase="eval")
            cfg = meta["model_config"]
            assert cfg["sequence_len"] == args.seq_len, f"{tag}: context {cfg['sequence_len']} != --seq-len {args.seq_len}"
            n, d, V = cfg["n_layer"], cfg["n_embd"], cfg["vocab_size"]
            mixture = meta["mixture"]
            row = {
                "model_tag": tag,
                "depth": n,
                "width": d,
                "N": 12 * n * d * d + V * d,  # course count of matrix parameters
                "h_web": mixture.get("fineweb", 0.0),
                "h_math": mixture.get("finemath", 0.0),
                "h_code": mixture.get("codeparrot", 0.0),
                "step": step,
                "tokens_seen": step * meta["total_batch_size"],
            }
            for name, batches in val_batches.items():
                row[f"{name}_bpb"] = evaluate_bpb(model, batches, len(batches), token_bytes)
            writer.writerow(row)
            f.flush()
            scores = " | ".join(f"{name}: {row[f'{name}_bpb']:.4f}" for name in sources)
            print0(f"{tag} step {step:4d} | {scores} | {time.time() - t0:.1f}s")
            del model
            if device_type == "cuda":
                torch.cuda.empty_cache()

print0(f"Done: {output}")
compute_cleanup()