# Can Small Open Language Models Tell When They Are Wrong?

[![Tests](https://github.com/Linerah/mmlu-confidence-calibration/actions/workflows/tests.yml/badge.svg)](https://github.com/Linerah/mmlu-confidence-calibration/actions/workflows/tests.yml)
![Python 3.10](https://img.shields.io/badge/python-3.10-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Confidence calibration of four open Qwen3.5 models (0.8B to 9B parameters) on all 14,042 MMLU test questions.** Three ways of extracting a confidence from a model are compared, recalibrated on held-out data, and tested as a rule for deciding which answers to trust.

Course project for CS388 Natural Language Processing (UT Austin), Uncertainty and Calibration track. **[Read the report (PDF)](report/main.pdf)**

## TL;DR

- **Smaller models are the most overconfident.** Accuracy rises from 43.0% (0.8B) to 77.7% (9B), while the expected calibration error (ECE) of the answer probability falls from 0.298 to 0.110.
- **Asking a model how sure it is does not work.** Stated confidence barely separates right from wrong answers (AUROC 0.50 to 0.60), and the 0.8B model states 100% on 99.9% of questions. Token probabilities and P(True) are far more informative.
- **Recalibration fixes the numbers, not the ranking.** Isotonic regression fit on 1,531 validation questions brings ECE below 0.05 for every model and estimate, but it keeps the order of the scores, so AUROC is essentially unchanged.
- **Confidence can decide when to answer.** If the 9B model answers only the half of questions it is most confident about, accuracy is 96.4%, against 77.7% on all questions.

## Results (MMLU test set, 14,042 questions)

| Model | Accuracy | Token-prob. ECE, raw → isotonic | AUROC: token / P(True) / stated | Accuracy on most confident 50% |
|---|---|---|---|---|
| Qwen3.5-0.8B | 43.0% | 0.298 → 0.021 | 0.67 / 0.72 / 0.50 | 54.2% |
| Qwen3.5-2B | 59.4% | 0.143 → 0.049 | 0.77 / 0.70 / 0.50 | 79.4% |
| Qwen3.5-4B | 72.4% | 0.109 → 0.016 | 0.83 / 0.82 / 0.56 | 93.2% |
| Qwen3.5-9B | 77.7% | 0.110 → 0.021 | 0.85 / 0.81 / 0.60 | 96.4% |

Full metrics with bootstrap confidence intervals, Brier scores and temperature scaling are in [`report/generated/results_table.csv`](report/generated/results_table.csv).

**Reliability diagrams** (red: raw confidence, blue: after isotonic recalibration; the dashed diagonal is perfect calibration):

![Reliability diagrams](report/generated/reliability_diagram.png)

**Selective prediction** (accuracy on the answered questions as the model abstains on its least confident ones):

![Selective prediction](report/generated/selective_prediction.png)

## Method

- **Models and data:** Qwen3.5 0.8B, 2B, 4B and 9B, zero-shot, on MMLU (57 subjects, four-option multiple choice). The validation split (1,531 questions) is used only to fit recalibration; all results are on the test split.
- **Three confidence estimates:**
  1. *Token probability:* probability of the chosen answer letter, computed from the logits.
  2. *P(True):* probability of "Yes" when the model is shown its own answer and asked whether it is correct.
  3. *Stated confidence:* a 0 to 100 number the model writes in its reply.
- **Recalibration:** isotonic regression for all three estimates, temperature scaling for the token probability.
- **Metrics:** ECE with bootstrap 95% intervals, Brier score, AUROC for separating right from wrong answers, and accuracy at a given coverage.
- **Engineering notes:** answer and Yes/No logits are recomputed in float32 from the final hidden state (bfloat16 rounding makes letters tie), and prompts are batched by identical token length so no padding is needed.

Limitations: one model family, one benchmark, and zero-shot prompting only. MMLU contains some ambiguous or mislabeled questions, so part of a model's uncertainty may come from the dataset rather than the model. The report proposes measuring confidence against human annotator disagreement (Galaxy Zoo, ChaosNLI) as future work; that is not part of this experiment.

## Reproduce

The metrics code has unit tests that run on any machine, without a GPU or model weights:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install numpy scipy scikit-learn pytest
.\.venv\Scripts\python -m pytest
```

The full experiment needs Python 3.10, an NVIDIA GPU and the pinned dependencies in `requirements.txt`. The rest of this section covers it.

Model weights are downloaded through Hugging Face when inference runs; you may need to accept the model providers' terms. The MMLU dataset and raw prediction files are not included.

```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Download the [original MMLU data](https://people.eecs.berkeley.edu/~hendrycks/data.tar) and place its `dev`, `val`, and `test` directories under `~\.cache\cs388_fp\mmlu`. Check the dataset and model licenses before use.

Run inference once for each model:

```powershell
.\.venv\Scripts\python run_inference.py Qwen/Qwen3.5-0.8B
.\.venv\Scripts\python run_inference.py Qwen/Qwen3.5-2B
.\.venv\Scripts\python run_inference.py Qwen/Qwen3.5-4B
.\.venv\Scripts\python run_inference.py Qwen/Qwen3.5-9B
.\.venv\Scripts\python analyze.py
.\.venv\Scripts\python report_tables.py
```

Inference writes validation and test JSONL files into the repository root. Those files include question text and are excluded from Git. Existing complete prediction files are skipped; remove or move the relevant file before deliberately rerunning that split. The analysis scripts read the prediction files and write tables and figures under `report/generated/`.

## Files

- `run_inference.py`, `mmlu.py`: dataset loading, prompting, and model inference.
- `metrics.py`, `analyze.py`, `report_tables.py`: calibration metrics, analysis, and report tables.
- `test_metrics.py`: unit tests for ECE, temperature scaling, isotonic recalibration, selective prediction and confidence parsing.
- `report/main.pdf`: submitted course report.
- `report/generated/`: saved summary metrics and figures from the submitted experiment.

## Author

Kevin Rafael Linera Hernandez, The University of Texas at Austin.

## License

Code is released under the [MIT License](LICENSE). The report is © the author; MMLU and the Qwen3.5 models are subject to their own licenses.
