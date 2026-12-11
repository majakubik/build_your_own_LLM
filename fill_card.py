import json, sys
path = sys.argv[1]
card = json.load(open(path))
card["team"] = "majapierrerafael"
how = {
  "fineweb":    "Pretraining, 10% of tokens (general web text, kept for language/chat ability). Passes over the data: less than 1.",
  "finemath":   "Pretraining, 50% of tokens (math web pages). 12 shards so the long run repeats it little. Passes over the data: between 1 and 2.",
  "codeparrot": "Pretraining, 40% of tokens (Python code). All 10 shards of the catalog export. Passes over the data: between 1 and 2.",
  "gsm8k":      "SFT, 4 epochs (grade-school math word problems, with calculator tool calls).",
  "mbpp":       "SFT, 8 epochs (Python programming problems).",
  "metamathqa": "SFT, first 50% of the shuffled source (~117K problems), 1 pass. Chosen among 3 SFT variants on the public validation suite: math family 10.6% -> 29.2%.",
  "smoltalk":   "SFT, 23K general chat conversations, 1 epoch (keeps the chat format).",
  "tinygsm":    "SFT, 200K problems with Python solutions, 1 epoch.",
}
for s in card["sources"]:
    s["how_used"] = how[s["name"]]
card["notes"] = (
  "All data from the course catalog, built with the standard pipeline (exact dedup, decontamination against the "
  "evaluation suites, seeded train/val splits); no synthetic data, no model-based filtering (data_flops = 0). "
  "Pretraining mixture fineweb/finemath/codeparrot = 0.1/0.5/0.4, chosen with a fitted data-mixture scaling law "
  "(additive law, Shukor et al.): 20 exploratory runs (d4 and d6, 10 mixtures, 210M tokens each, constant LR, a "
  "checkpoint every 100 steps), loss measured on held-out math/code text (val splits of gsm8k, tinygsm, mbpp, never "
  "trained on). Fit error 0.9%, leave-one-mixture-out ~1% inside the tested range; optimum 0.10/0.49/0.41, confirmed "
  "by a d6 run on the predicted mixture (best of all runs). Exploratory runs are not part of the submitted checkpoint "
  "(README 5.4). Final model: d14, ~2.45B pretraining tokens, total 2.91e18 FLOPs."
)
json.dump(card, open(path, "w"), indent=2)
print("filled", path)
