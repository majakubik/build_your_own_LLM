# A math and code language model under a 3e18 FLOPs budget

CS-433 Machine Learning (EPFL), Project 2, Option A. Team **majarafael**: Maja Kubik and Rafael
Pizarro.

We train a language model from scratch, with at most 3e18 training FLOPs, to solve grade-school math and basic Python
problems. We use small, cheap runs to fit a *data-mixture scaling law*, take the pretraining mixture it predicts,
and spend almost the whole budget on one larger model trained on that mixture.

| | Baseline | **Our model** |
|---|---|---|
| Validation score (%) | 8.87 | **33.60** |
| Math / code (%) | 4.74 / 13.0 | **29.16 / 38.04** |
| Model | d12, 110M parameters | d14, 164M parameters |
| Training compute | 35.2% of the budget | 2.910e18 FLOPs, 97.0% of the budget |

`d14` means a Transformer with 14 layers; the width is always 64 × the depth.
The code is built on the course starter kit, a fork of [nanochat](https://github.com/karpathy/nanochat). Its original
documentation is in [STARTER_README.md](STARTER_README.md).

## Setup

You need Linux, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra gpu && source .venv/bin/activate
export NANOCHAT_BASE_DIR=/path/with/space/nanochat   # data, tokenizer and checkpoints go here
```

Without uv, use `pip install -r requirements.txt` (Python 3.10 or newer).

## Evaluate our model

The trained model is attached to the [latest release](https://github.com/majakubik/build_your_own_LLM/releases/latest)
as `submission_d14_mmqa.tar.gz`. It contains the checkpoint with its compute ledger, the tokenizer, the data card and
the runner. Download it to the root of the repository, then:

```bash
tar xzf submission_d14_mmqa.tar.gz
python -m scripts.evaluate --submission submission_d14_mmqa
```

This should print a final score of about 33.60 and `status: OK, within budget`. Scores can move by a few tenths of a
point between GPU types.

## Rebuild the model from scratch

```bash
bash runs/experiment.sh            # 1 GPU
NPROC=4 bash runs/experiment.sh    # 4 GPUs
```

[`runs/experiment.sh`](runs/experiment.sh) runs every step, with no manual work in between:

| Step | What it does | FLOPs |
|---|---|---|
| 1. Data | Downloads, deduplicates and decontaminates the sources in [`final_math_code.json`](configs/data/final_math_code.json) | not counted |
| 2. Tokenizer | Trains the fixed course tokenizer | not counted |
| 3. Pretraining | d14, 4,680 steps, 2.45B tokens: 10% FineWeb, 50% FineMath, 40% CodeParrot | 2.796e18 (93.2%) |
| 4. SFT | GSM8K ×4, MBPP ×8, TinyGSM ×1, SmolTalk ×1, MetaMathQA ×0.5 | 1.135e17 (3.8%) |
| 5. Evaluation | Official solver on the validation suite | not counted |
| 6. Packaging | Writes `submission_d14_final/` | not counted |

In the SFT mixture, ×4 means four passes over the source, and ×0.5 means one pass over the first half of it
(shuffled with a fixed seed). We do not use the RL stage, and no model was used to select data (C_data = 0).

Pretraining took about 6.4 hours on one L40S GPU. The data build takes extra time and about 30 GB of disk.
For a quick test of the whole script with a tiny model (its score is meaningless):

```bash
DEPTH=4 ITERS=20 TAG=test bash runs/experiment.sh
```

[`jobs/final_model.sbatch`](jobs/final_model.sbatch) is the Slurm job for EPFL's Kuma cluster. Adapt its paths and account
first.

## How we chose the recipe

### 1. Pretraining mixture: the additive law

We trained 10 mixtures of FineWeb, FineMath and CodeParrot at two sizes (d4 and d6, 20 runs), with 210M tokens per run.
The learning rate is constant after warmup, so every checkpoint is a usable data point. For each checkpoint we
measure the loss in bits per byte (bpb, lower is better) on held-out GSM8K, TinyGSM and MBPP text, and average the three.
We then fit the additive law of Shukor et al., *Scaling Laws for Optimal Data Mixtures*:

$$L = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}} + \frac{1}{\sum_i C_i h_i^{\gamma_i}}$$

where N is the number of parameters, D the number of training tokens, and h_i the share of source i.

| | First fit (17 runs), used to choose the mixture | Refit on all 20 runs |
|---|---|---|
| Mean fit error | 0.91% | 0.92% |
| Mean error on a mixture left out of the fit | 1.47% (max 4.66%) | 1.75% (max 8.06%) |
| Best mixture inside the tested range (FineWeb / FineMath / CodeParrot) | **0.10 / 0.50 / 0.40** | 0.10 / 0.49 / 0.41 |

We chose the mixture with the first fit, then checked it with a d6 run that is in neither fit. That run reached
1.138 bpb, against 1.117 predicted (1.9% error). It is practically tied with the best d6 run of the full sweep
(0.1 / 0.45 / 0.45, also 1.138), so the optimum is flat. The first fit is in
[`fit_law.ipynb`](experiments/fit_law.ipynb) (data in `results.csv`), the refit in
[`fit_law_refit.ipynb`](experiments/fit_law_refit.ipynb) (data in `results_refit.csv`).

With only two model sizes, the size term (A, α) is poorly determined. We use the law to choose the mixture, not the model size.

To reproduce:

```bash
python -m scripts.prepare_data --config configs/data/example_math_code.json
python -m scripts.tok_train
bash experiments/sweep.sh                                                              # 20 runs
MIXFILE=experiments/opt.txt DEPTHS="6" bash experiments/sweep.sh                       # d6 run on the chosen mixture
python -m experiments.target_loss --out experiments/results_refit.csv                  # loss of every checkpoint
python -m experiments.target_loss --prefix mix_d6_opt --out experiments/opt.csv
```

Then run the notebooks from the `experiments/` folder. They only need the CSV files, which are in the repository, so they
work without a GPU.

### 2. Check with a larger grid and the joint law

In the joint law, the size and data terms also depend on the mixture, so it needs more model sizes. We fitted both laws
on a larger grid (v3, 34 runs) and searched for the best model size, number of tokens and mixture under the budget:

- With our primary objective (the mean loss on held-out FineMath and CodeParrot), the optimum is at depth 14, with the mixture
  0.10 / 0.37 / 0.53.
- The mixture of our final model is predicted within 0.4% of that optimum, so we kept the model instead of retraining it.

The analysis is in [`mixture_laws/mix_law_analysis.ipynb`](mixture_laws/mix_law_analysis.ipynb). Its extra packages are in
[`mixture_laws/requirements.txt`](mixture_laws/requirements.txt). The grids in [`mixture_laws/data/`](mixture_laws/data)
use 10 mixtures and up to four sizes:

| Grid | Sizes | Tokens per run |
|---|---|---|
| v1 | d4, d6, d8, d12 | 68M |
| v2 | d4, d6, d8, d12 | 270M |
| v3 | d4, d6, d8 (10 mixtures), d12 (4 mixtures) | 1.08B |

Only v3 is used for the fits. The grids should not be mixed in one fit: the weight-decay schedule depends on the length of the run, so the same step
is not comparable between them. `grid_v3_bpb.csv` has the loss on held-out FineMath and CodeParrot, and
`grid_v3_sft_bpb.csv` the loss on the same math and code text as above.

To reproduce v3 on a Slurm cluster (first set `NANOCHAT_BASE_DIR` and the account in the job files):

```bash
sbatch jobs/data_prep_exp.sh
sbatch jobs/tokeniser_train.sh                                      # after the data job
sbatch --array=0-30,36,38,39%4 jobs/pretrain_grid_v3.sbatch         # after the tokenizer job
sbatch jobs/evaluate_grid_v3.sbatch                                 # after all the runs
sbatch jobs/target_loss_grid.sbatch
```

### 3. SFT mixture

We compared four SFT mixtures on the same pretrained d14 model, using the validation suite (accuracy in %):

| SFT mixture | Score | arithmetic | gsm8k_easy | python_math | mbpp_easy | Total FLOPs |
|---|---|---|---|---|---|---|
| Base: GSM8K ×4, MBPP ×8, TinyGSM ×1, SmolTalk ×1 | 22.67 | 7.5 | 13.6 | 57.5 | 12.1 | 2.879e18 |
| **Base + MetaMathQA ×0.5** | **33.60** | 17.5 | 40.8 | 64.0 | 12.1 | 2.910e18 |
| Base + MetaMathQA ×1 | 32.73 | 18.5 | 44.2 | 60.5 | 7.7 | 2.941e18 |
| Base + MetaMathQA ×0.5, with GSM8K ×8 | 27.57 | 11.5 | 34.7 | 52.0 | 12.1 | 2.916e18 |

The full outputs are in [`results/`](results). Exploratory runs and the rejected SFT variants are not part of the
submitted model, so they do not count toward the budget.

## Repository layout

| Path | Content |
|---|---|
| [`runs/experiment.sh`](runs/experiment.sh) | Rebuilds the submitted model from scratch |
| [`configs/data/`](configs/data) | Data configs: `final_math_code` (final model), `example_math_code` (sweep), `scaling_laws` (grids) |
| [`experiments/`](experiments) | First mixture sweep: runs, loss measurement, law fits and results |
| [`mixture_laws/`](mixture_laws) | Larger grids: results, additive and joint law analysis, figures |
| [`jobs/`](jobs), `runs/pretrain_grid*.sh` | Slurm jobs and scripts (final model and larger grids) |
| [`results/`](results) | Validation results of the four SFT variants |
| [`submission/`](submission) | Data card and data manifest of the submitted model (the weights are in the release) |
| `reproducibility/manifests/` | Data manifests of the grid runs |
| `nanochat/`, `scripts/`, `solvers/`, `tasks/`, `data/val/` | Course starter kit: model, training, data pipeline and evaluation |

## Data

All training data comes from the course catalog: FineWeb, FineMath, CodeParrot, GSM8K, MBPP, TinyGSM, MetaMathQA and
SmolTalk. The course pipeline removes exact duplicates and every document that overlaps the evaluation problems. For our
final data this removed 23 documents: 12 from FineMath, 5 from MBPP, 5 from SmolTalk and 1 from TinyGSM. We created no
data ourselves.

## License and credits

MIT license, see [LICENSE](LICENSE). The code is adapted from nanochat (© Andrej Karpathy) and the CS-433 starter kit.
The mixture laws come from Shukor et al., *Scaling Laws for Optimal Data Mixtures*.
