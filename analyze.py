import csv
import json
import os
import matplotlib
matplotlib.use("Agg") # save figures to files without opening a window
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8}) # figures are drawn close to the width of the report page, so the text stays readable there
import numpy as np
from metrics import (accuracy, mean_confidence, ece, brier, auroc, reliability_bins, fit_isotonic, fit_temperature,
                     max_prob, selective_curve, accuracy_at_coverage, bootstrap_ci)

MODELS = ["Qwen3.5-0.8B", "Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B"]
# name of each confidence in the predictions file -> name shown in the table and figures
METHODS = {"token_confidence": "Token probability", "p_true": "P(True)", "stated_confidence": "Stated confidence"}
FULL_SIZES = {"validation": 1531, "test": 14042} # number of questions in the full MMLU splits
MIN_BIN_COUNT = 10 # reliability diagram: a bin with fewer questions than this is too noisy to plot
OUTPUT_DIR = os.path.join("report", "generated") # the table and figures are saved where the report reads them

# 1. Read one predictions file into a list of rows
def load_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows

# Turn rows into (conf, correct) arrays for one method.
# stated_confidence is None when the model's reply had no number; those rows are dropped for that method only.
def conf_and_correct(rows, key):
    kept = [row for row in rows if row[key] is not None]
    conf = np.array([row[key] for row in kept], dtype=float)
    correct = np.array([row["correct"] for row in kept], dtype=float)
    return conf, correct

# 2. Analyze one model. Recalibration is always fitted on the validation split and applied to the test split.
# Returns the test confidences of each method before and after recalibration:
#   {method: {"correct": ..., "raw": ..., "isotonic": ...}}, plus "temperature" for token confidence
def analyze_model(model):
    val_rows = load_rows(f"{model}_validation_predictions.jsonl")
    test_rows = load_rows(f"{model}_test_predictions.jsonl")
    results = {}
    # Isotonic recalibration for each of the 3 methods
    for key in METHODS:
        val_conf, val_correct = conf_and_correct(val_rows, key)
        test_conf, test_correct = conf_and_correct(test_rows, key)
        iso = fit_isotonic(val_conf, val_correct) # fit on validation: raw confidence -> actual accuracy
        results[key] = {"correct": test_correct, "raw": test_conf, "isotonic": iso.predict(test_conf)} # apply to test
    # Temperature scaling, for token confidence only (it needs the 4 raw letter logits)
    val_logits = np.array([row["letter_logits"] for row in val_rows])
    test_logits = np.array([row["letter_logits"] for row in test_rows])
    val_gold = np.array([row["gold"] for row in val_rows])
    T = fit_temperature(val_logits, val_gold) # fit on validation
    results["token_confidence"]["temperature"] = max_prob(test_logits, T) # apply to test: softmax(logits / T), then the top probability
    # One line about this model's run
    unparsed = sum(row["stated_confidence"] is None for row in test_rows)
    letter_mass = np.mean([row["letter_mass"] for row in test_rows])
    yes_no_mass = np.mean([row["yes_no_mass"] for row in test_rows])
    print(f"{model}: validation {len(val_rows)} questions, test {len(test_rows)} questions, temperature T={T:.2f}, "
          f"stated confidence not parsed for {unparsed} test questions, "
          f"probability on A-D {letter_mass:.1%}, on Yes/No {yes_no_mass:.1%}")
    if len(val_rows) != FULL_SIZES["validation"] or len(test_rows) != FULL_SIZES["test"]:
        print("  NOTE: these are not the full MMLU splits, so the numbers below only test the code")
    return results

# 3. Main table: one line per model, method and version of the confidence (raw, isotonic, temperature)
def table_rows(all_results):
    rows = []
    for model, results in all_results.items():
        for key, name in METHODS.items():
            correct = results[key]["correct"]
            for version in ["raw", "isotonic", "temperature"]:
                if version not in results[key]: # temperature exists only for token confidence
                    continue
                conf = results[key][version]
                ece_low, ece_high = bootstrap_ci(ece, conf, correct) # 95% interval of the ECE
                rows.append({
                    "model": model,
                    "method": name,
                    "confidence": version,
                    "n": len(conf), # test questions used (fewer when a stated confidence could not be parsed)
                    "accuracy": accuracy(correct),
                    "mean_confidence": mean_confidence(conf),
                    "ece": ece(conf, correct),
                    "ece_ci_low": ece_low,
                    "ece_ci_high": ece_high,
                    "brier": brier(conf, correct),
                    "auroc": auroc(conf, correct),
                    "accuracy_at_50_coverage": accuracy_at_coverage(conf, correct, 0.5), # accuracy on the most confident half
                })
    return rows

def print_table(rows):
    print(f"{'Model':<14}{'Method':<19}{'Confidence':<13}{'n':>6}{'Acc':>7}{'Conf':>7}{'ECE':>7}  {'ECE 95% CI':<16}{'Brier':>6}{'AUROC':>7}{'Acc@50%':>9}")
    for r in rows:
        print(f"{r['model']:<14}{r['method']:<19}{r['confidence']:<13}{r['n']:>6}{r['accuracy']:>7.3f}{r['mean_confidence']:>7.3f}"
              f"{r['ece']:>7.3f}  [{r['ece_ci_low']:.3f}, {r['ece_ci_high']:.3f}]  {r['brier']:>6.3f}{r['auroc']:>7.3f}{r['accuracy_at_50_coverage']:>9.3f}")

# Same table as a CSV file (opens in Excel). 6 decimals are kept so that report_tables.py can round to 3 without rounding twice.
def save_table(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: round(value, 6) if isinstance(value, float) else value for name, value in row.items()})

# 4. Reliability diagram: one column per model, one row per method.
# Each point is one confidence bin: x = average confidence in the bin, y = accuracy in the bin.
# Points on the dashed diagonal are perfectly calibrated; points below it are overconfident.
def plot_reliability(all_results, path):
    models = list(all_results)
    fig, axes = plt.subplots(len(METHODS), len(models), figsize=(1.75 * len(models) + 0.5, 1.7 * len(METHODS)), squeeze=False, sharex=True, sharey=True)
    for col, model in enumerate(models):
        for row, (key, name) in enumerate(METHODS.items()):
            ax = axes[row, col]
            ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1) # perfect calibration
            for version, label, color in [("raw", "raw", "tab:red"), ("isotonic", "recalibrated (isotonic)", "tab:blue")]:
                count, mean_conf, bin_accuracy = reliability_bins(all_results[model][key][version], all_results[model][key]["correct"])
                shown = count >= MIN_BIN_COUNT
                # clip_on=False keeps a point at confidence 1.0 from being cut off by the edge of the plot
                ax.plot(mean_conf[shown], bin_accuracy[shown], marker="o", markersize=3, color=color, label=label, clip_on=False)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
            if row == 0:
                ax.set_title(model, fontsize=9)
            if row == len(METHODS) - 1:
                ax.set_xlabel("confidence")
            if col == 0:
                ax.set_ylabel(f"{name}\naccuracy")
    axes[-1, 0].legend(loc="upper left", fontsize=6) # bottom-left panel, where the legend covers no points
    fig.tight_layout()
    fig.savefig(path + ".pdf") # for the report
    fig.savefig(path + ".png", dpi=200) # for a quick look
    plt.close(fig)

# 5. Selective prediction: one panel per model, one line per method (raw confidences).
# x = coverage (share of questions answered, most confident first), y = accuracy on the answered questions.
# A useful confidence gives a line that is high on the left and falls to the overall accuracy; a useless one stays flat.
def plot_selective(all_results, path):
    models = list(all_results)
    fig, axes = plt.subplots(1, len(models), figsize=(1.75 * len(models) + 0.5, 2.2), squeeze=False, sharey=True)
    for col, model in enumerate(models):
        ax = axes[0, col]
        for key, name in METHODS.items():
            coverage, curve_accuracy = selective_curve(all_results[model][key]["raw"], all_results[model][key]["correct"])
            shown = coverage >= 0.05 # the first few answers alone give a very jumpy accuracy
            ax.plot(coverage[shown], curve_accuracy[shown], label=name)
        overall = accuracy(all_results[model]["token_confidence"]["correct"]) # accuracy when every question is answered
        ax.axhline(overall, linestyle="--", color="gray", linewidth=1)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_title(model, fontsize=9)
        ax.set_xlabel("coverage")
    axes[0, 0].set_ylabel("accuracy on answered questions")
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path + ".pdf") # for the report
    fig.savefig(path + ".png", dpi=200) # for a quick look
    plt.close(fig)

# 6. Run everything for the models whose predictions exist
# (only when this file is run directly, so report_tables.py can import the functions above without rerunning it)
if __name__ == "__main__":
    all_results = {}
    for model in MODELS:
        if os.path.exists(f"{model}_validation_predictions.jsonl") and os.path.exists(f"{model}_test_predictions.jsonl"):
            all_results[model] = analyze_model(model)
        else:
            print(f"{model}: predictions not found yet, skipping")
    if all_results:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        rows = table_rows(all_results)
        print_table(rows)
        save_table(rows, os.path.join(OUTPUT_DIR, "results_table.csv"))
        plot_reliability(all_results, os.path.join(OUTPUT_DIR, "reliability_diagram"))
        plot_selective(all_results, os.path.join(OUTPUT_DIR, "selective_prediction"))
        print(f"Saved results_table.csv, reliability_diagram (.pdf and .png) and selective_prediction (.pdf and .png) in {OUTPUT_DIR}")