"""
Loss of every sweep checkpoint on math/code target text -> experiments/results.csv
    python -m experiments.target_loss
Target text: the held-out val splits of the SFT sources gsm8k, tinygsm, mbpp, read as plain text
(we only measure on them, we never train on them).
"""
import os, re, json, csv, math, argparse
import torch
from nanochat.common import get_base_dir, autodetect_device_type
from nanochat.checkpoint_manager import build_model
from nanochat.tokenizer import get_tokenizer, get_token_bytes

parser = argparse.ArgumentParser()
parser.add_argument("--prefix", default="mix_", help="only checkpoint dirs whose tag starts with this")
parser.add_argument("--max-docs", type=int, default=500, help="target documents per source")
parser.add_argument("--out", default="experiments/results.csv")
args = parser.parse_args()

TARGETS = ["gsm8k", "tinygsm", "mbpp"]
SOURCES = ["fineweb", "finemath", "codeparrot"]
base = get_base_dir()
device = torch.device(autodetect_device_type())
tokenizer = get_tokenizer()
token_bytes = get_token_bytes(device=device)

def text_of(content):
    return content if isinstance(content, str) else "".join(p["text"] for p in content)

def load_target(name):
    docs = []
    with open(os.path.join(base, "data", "sft", name, "val.jsonl"), encoding="utf-8") as f:
        for line in f:
            conv = json.loads(line)
            docs.append("\n\n".join(text_of(m["content"]) for m in conv["messages"]))
            if len(docs) == args.max_docs:
                break
    return docs

@torch.no_grad()
def bpb(model, docs, batch_size=16, max_len=1024):
    """Bits per byte of the docs (same metric as nanochat's val_bpb, but on fixed text)."""
    seqs = [ids[:max_len + 1] for ids in tokenizer.encode(docs, prepend=tokenizer.get_bos_token_id())]
    nats, nbytes = 0.0, 0
    for i in range(0, len(seqs), batch_size):
        batch = seqs[i:i + batch_size]
        T = max(len(s) for s in batch) - 1
        x = torch.zeros(len(batch), T, dtype=torch.long)
        y = torch.full((len(batch), T), -1, dtype=torch.long)   # -1 = padding, ignored by the loss
        for j, s in enumerate(batch):
            x[j, :len(s) - 1] = torch.tensor(s[:-1])
            y[j, :len(s) - 1] = torch.tensor(s[1:])
        x, y = x.to(device), y.to(device)
        loss = model(x, y, loss_reduction="none").view(-1)
        y = y.view(-1)
        b = token_bytes[y.clamp(min=0)] * (y >= 0)             # bytes of each target token (0 for padding/special)
        nats += (loss * (b > 0)).sum().item()
        nbytes += b.sum().item()
    return nats / (math.log(2) * nbytes)

targets = {name: load_target(name) for name in TARGETS}
print({name: len(d) for name, d in targets.items()}, "target documents")

rows = []
root = os.path.join(base, "base_checkpoints")
for tag in sorted(os.listdir(root)):
    if not tag.startswith(args.prefix):
        continue
    ckpt_dir = os.path.join(root, tag)
    steps = sorted(int(m.group(1)) for f in os.listdir(ckpt_dir) if (m := re.match(r"model_(\d+)\.pt$", f)))
    for step in steps:
        model, _, meta = build_model(ckpt_dir, step, device, phase="eval")
        counts = model.num_scaling_params()
        row = {"run": tag, "depth": meta["model_config"]["n_layer"], "step": step,
               "N": counts["transformer_matrices"] + counts["lm_head"],
               "D": step * meta["total_batch_size"]}
        for s in SOURCES:
            row[f"h_{s}"] = meta["mixture"].get(s, 0.0)
        for name, docs in targets.items():
            row[f"bpb_{name}"] = bpb(model, docs)
        row["bpb_target"] = sum(row[f"bpb_{n}"] for n in TARGETS) / len(TARGETS)
        rows.append(row)
        print(row)
        del model
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
print(f"wrote {len(rows)} rows to {args.out}")
