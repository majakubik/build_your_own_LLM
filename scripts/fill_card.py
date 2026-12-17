"""
Fill in the how_used and notes fields of the data card that make_submission writes.

python -m scripts.fill_card submission_d14_final/data_card.json
"""
import json, sys
path = sys.argv[1]
card = json.load(open(path))
card["team"] = "majarafael"
how = {
  "fineweb":    "Pretraining, 10% of tokens (general web text, kept for language/chat ability). Passes over the data: less than 1.",
  "finemath":   "Pretraining, 50% of tokens (math web pages). 12 shards so the long run repeats it little. Passes over the data: between 1 and 2.",
  "codeparrot": "Pretraining, 40% of tokens (Python code). All 10 shards of the catalog export. Passes over the data: between 1 and 2.",
  "gsm8k":      "SFT, 4 epochs (grade-school math word problems, with calculator tool calls).",
  "mbpp":       "SFT, 8 epochs (Python programming problems).",
  "metamathqa": "SFT, first 50% of the shuffled source (~117K problems), 1 pass. Chosen among 4 SFT variants on the public validation suite: math family 10.6% -> 29.2%.",
  "smoltalk":   "SFT, 23K general chat conversations, 1 epoch (keeps the chat format).",
  "tinygsm":    "SFT, 200K problems with Python solutions, 1 epoch.",
}
for s in card["sources"]:
    s["how_used"] = how[s["name"]]
card["notes"] = (
    "All data from the course catalog, built with the standard pipeline (exact dedup, decontamination against the evaluation suites, seeded train/val splits); no synthetic data, no model-based filtering (data_flops = 0). Pretraining mixture fineweb/finemath/codeparrot = 0.1/0.5/0.4, chosen before the final run with an additive data-mixture scaling law (Shukor et al.) fitted on the first 17 runs of a small sweep (d4 and d6, 210M tokens per run, constant LR, a checkpoint every 100 steps), with the loss measured on held-out math/code text (val splits of gsm8k, tinygsm, mbpp, never trained on). Fit error 0.91%, mean leave-one-mixture-out error 1.47% (max 4.66%); optimum inside the tested range 0.10/0.50/0.40. A d6 run on this mixture reached 1.138 bpb against 1.117 predicted (1.9% error), the lowest of the d6 runs finished at that time. Completing the sweep to 20 runs after the choice moved the optimum only to 0.10/0.49/0.41. Exploratory runs are not part of the submitted checkpoint. Final model: d14, 2.45B pretraining tokens, SFT with gsm8k:4, mbpp:8, tinygsm:1, smoltalk:1, metamathqa:0.5, total 2.910e18 FLOPs (97.0% of B)."
)
json.dump(card, open(path, "w"), indent=2)
print("filled", path)
