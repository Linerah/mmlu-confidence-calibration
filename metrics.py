import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

# Every function takes NumPy arrays: conf = confidences 0-1, correct = 0/1 (was the model's answer right?)
#
# Pipeline and where each group is used:
#   1. run_inference.py -> raw confidences for the validation and test splits
#   2. MEASURE        -> how good are the raw confidences on test?            (group 1)
#   3. RECALIBRATE    -> fit on validation, apply to test                     (group 2)
#   4. MEASURE again  -> same metrics on the recalibrated test confidences    (group 1)
#   5. USE IT         -> when should the model answer or abstain?             (group 3)
#   6. CHECK          -> are the differences real or just luck?               (group 4)

#===================================================
# GROUP 1: MEASURE CALIBRATION
# Used before AND after recalibration, to compare. Results go in the main table and the reliability diagram.
#===================================================

def accuracy(correct):
    return np.mean(correct)

# ECE (Expected Calibration Error) measures how far a model's confidence is from how often it's actually right.
def ece(conf, correct, n_bins=10): 
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece_value = 0.0
    for i in range(n_bins):
        bin_lower = bin_edges[i]
        bin_upper = bin_edges[i + 1]
        in_bin = (conf > bin_lower) & (conf <= bin_upper)
        if i == 0:
            in_bin |= conf == 0  # bins are (lower, upper], so a confidence of exactly 0 goes in the first bin
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(correct[in_bin])
            avg_conf_in_bin = np.mean(conf[in_bin])
            ece_value += np.abs(avg_conf_in_bin - accuracy_in_bin) * prop_in_bin
    return ece_value

#The Brier score is the average squared difference between a model's confidence and what actually happened (1 = right, 0 = wrong)
def brier(conf, correct):
    return ((conf - correct) ** 2).mean()

# AUROC: how well confidence ranks right answers above wrong ones (0.5 = random, 1 = perfect)
def auroc(conf, correct):
    correct = np.asarray(correct, dtype=bool)
    if correct.all() or not correct.any():  # undefined when every answer is right, or every answer is wrong
        return float("nan")
    return roc_auc_score(correct, conf)

# Mean confidence: the average confidence. ECE says how far off the model is but not which way,
# so compare this with accuracy (higher = overconfident, lower = underconfident)
def mean_confidence(conf):
    return np.mean(conf)

# Reliability bins: splits the questions into 10 confidence bins and gives, per bin, how many questions,
# the average confidence and the actual accuracy. This is the data for the reliability diagram (main figure).
# Uses the same (lower, upper] bins as ece(), so the figure and the ECE number agree.
def reliability_bins(conf, correct, n_bins=10):
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    index = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1) # bin number 0-9 for each question
    count = np.bincount(index, minlength=n_bins) # questions per bin
    with np.errstate(invalid="ignore", divide="ignore"): # empty bins give 0/0 = NaN; hide the warning
        mean_conf = np.bincount(index, weights=conf, minlength=n_bins) / count # sum of confidences per bin / count
        bin_accuracy = np.bincount(index, weights=correct, minlength=n_bins) / count # number right per bin / count
    return count, mean_conf, bin_accuracy

#===================================================
# GROUP 2: RECALIBRATION (fix the confidences)
# Fit on the validation split, then apply to the test split (never fit on test).
# Only the confidence number changes; the model's answers and accuracy stay the same.
# Main method: fit_isotonic (all 3 confidences). Optional baseline: fit_temperature + max_prob (token confidence only).
#===================================================

# Max prob: applies a temperature to the 4 letter logits, then gives the top probability (the new confidence)
def max_prob(logits, temperature=1.0):
    return softmax(np.asarray(logits, dtype=float) / temperature, axis=1).max(axis=1)

# Temperature scaling: finds one number T to divide the letter logits by before the softmax.
# T > 1 makes the model less confident, T < 1 more confident. Standard fix from Guo et al. 2017.
# Only works for token confidence, because it needs the raw letter logits (questions x 4).
def fit_temperature(logits, gold):
    logits = np.asarray(logits, dtype=float)
    gold = np.asarray(gold, dtype=int)
    rows = np.arange(len(gold))

    # how badly softmax(logits / T) predicts the right answers (lower = better);
    # we search over log(T) so T always stays positive
    def nll(log_t):
        return -log_softmax(logits / np.exp(log_t), axis=1)[rows, gold].mean()

    result = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded") # try T between 0.05 and 20
    return float(np.exp(result.x))

# Isotonic regression: learns "when the model says X, it is really right Y% of the time" and maps X to Y.
# The map only goes up, so the order of the scores (and AUROC) stays the same while ECE drops.
# Works for all 3 methods, because it only needs conf and correct.
def fit_isotonic(conf, correct):
    model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    return model.fit(np.asarray(conf, dtype=float), np.asarray(correct, dtype=float))

#===================================================
# GROUP 3: SELECTIVE PREDICTION (use the confidence)
# The model may skip questions it is unsure about. Does its confidence pick the right ones to skip?
# Used for the analysis section: accuracy when the model only answers confident questions.
#===================================================

# Selective curve: sorts questions from most to least confident and gives the accuracy when keeping the top 1, 2, 3, ...
# If confidence is useful, accuracy is high at the top and falls toward overall accuracy; if useless, it stays flat.
# Tied confidences (e.g. stated confidence is almost always 1.0) each count as their group's average,
# so the result does not depend on the order of the questions in the file.
def selective_curve(conf, correct):
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    order = np.argsort(-conf, kind="stable") # question indices, most confident first
    _, group, group_size = np.unique(conf[order], return_inverse=True, return_counts=True) # which tie group each question is in
    expected = (np.bincount(group, weights=correct[order]) / group_size)[group] # each question's group accuracy
    kept = np.arange(1, len(conf) + 1) # number of questions kept: 1, 2, ..., n
    return kept / len(conf), np.cumsum(expected) / kept # (coverage, accuracy on the kept questions)

# Accuracy at coverage: one point of the curve, e.g. coverage 0.5 = accuracy on the most confident half.
# A single number for the results table.
def accuracy_at_coverage(conf, correct, coverage):
    _, curve_accuracy = selective_curve(conf, correct)
    return float(curve_accuracy[max(int(np.ceil(coverage * len(curve_accuracy))) - 1, 0)]) # position of that coverage in the curve

# Threshold stats: answer only if conf >= threshold (e.g. 0.9).
# Returns (fraction of questions answered, accuracy on those). Best used after recalibration.
def threshold_stats(conf, correct, threshold):
    accepted = np.asarray(conf, dtype=float) >= threshold
    if not accepted.any(): # nothing passes the threshold, so there is no accuracy to report
        return 0.0, float("nan")
    return float(accepted.mean()), float(np.asarray(correct, dtype=float)[accepted].mean())

#===================================================
# GROUP 4: STATISTICS (is the result real?)
# Used on any metric above to add 95% intervals in the report tables.
#===================================================

# Bootstrap confidence interval: tells whether a result is real or just luck.
# Resamples the questions with replacement 1,000 times, recomputes the metric each time,
# and returns the range that holds the middle 95%. If two methods' ranges don't overlap, one is really better.
def bootstrap_ci(metric, conf, correct, n_boot=1000, seed=0, alpha=0.05):
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(seed) # fixed seed so the interval is the same every run
    n = len(conf)
    stats = []
    for _ in range(n_boot):
        sample = rng.integers(0, n, n) # n random question indices; some repeat, some are left out
        stats.append(metric(conf[sample], correct[sample]))
    low, high = np.quantile(stats, [alpha / 2, 1 - alpha / 2]) # 2.5th and 97.5th percentiles
    return float(low), float(high)


#===================================================
# Quick check: run "python metrics.py" to print the group 1 metrics for one predictions file
#===================================================
if __name__ == "__main__":
    import json
    with open("Qwen3.5-0.8B_test_predictions.jsonl") as f:
        rows = [json.loads(line) for line in f]
    for key in ["token_confidence", "p_true", "stated_confidence"]:
        # stated_confidence is None when the model's reply had no number; drop those rows for this method only
        kept = [row for row in rows if row[key] is not None]
        conf = np.array([row[key] for row in kept], dtype=float)
        correct = np.array([row["correct"] for row in kept], dtype=float)
        print(f"{key}: n={len(kept)} (dropped {len(rows) - len(kept)}), "
              f"accuracy={accuracy(correct):.3f}, ECE={ece(conf, correct):.3f}, "
              f"AUROC={auroc(conf, correct):.3f}, Brier={brier(conf, correct):.3f}")
