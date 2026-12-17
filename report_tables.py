# Writes the LaTeX tables of the report into report/generated/, straight from the results,
# so that no number in the report is typed by hand.
# Run "python analyze.py" first: the main table is read from the results_table.csv that it saves.
import collections
import csv
import os
import numpy as np
import mmlu
from analyze import MODELS, METHODS, OUTPUT_DIR, load_rows, analyze_model
from metrics import fit_temperature, threshold_stats

THRESHOLDS = [0.7, 0.8, 0.9] # "answer only if the recalibrated confidence is at least this"
REPLIES = [100, 99, 95, 90, 0] # stated-confidence replies that get their own column; all others go under "other"

#===================================================
# Helpers
#===================================================

# Short model name for the tables: Qwen3.5-0.8B -> 0.8B
def short(model):
    return model.replace("Qwen3.5-", "")

# A share between 0 and 1 as a percentage with one decimal: 0.4304 -> 43.0
def pct(value):
    return f"{100 * value:.1f}"

# Make a piece of plain text safe for LaTeX: escape its special characters and turn "..." into LaTeX quotes
def latex_text(text):
    for character in "&%$#_":
        text = text.replace(character, "\\" + character)
    parts = text.split('"')
    return "".join(part + ("``" if i % 2 == 0 else "''") for i, part in enumerate(parts[:-1])) + parts[-1]

# Save one table: its column format, its header and one line per row (rules come from the booktabs package)
def write_table(name, column_format, header, lines):
    path = os.path.join(OUTPUT_DIR, name)
    with open(path, "w") as f:
        f.write("\\begin{tabular}{" + column_format + "}\n\\toprule\n" + header + "\n\\midrule\n")
        f.write("\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    print("Saved", path)

# Subject -> one of the 4 broad categories (STEM, Humanities, Social sciences, Other)
category_of_subcategory = {subcategory: category for category, subcategories in mmlu.CATEGORIES.items() for subcategory in subcategories}
def category_of(subject):
    return category_of_subcategory[mmlu.SUBCATEGORY[subject]]

#===================================================
# The tables
#===================================================

# Prompts: what the model is asked for each of the three methods, taken from the constants in mmlu.py
def prompts_table():
    question = "[question and options A--D]"
    lines = [
        f"Token probability & {question} \\newline {latex_text(mmlu.ANSWER_INSTRUCTION)} & "
        "Probability of the chosen letter, from a softmax over the logits of A, B, C and D \\\\",
        "\\addlinespace",
        f"P(True) & New conversation: {question} \\newline Proposed answer: [chosen letter and its text] \\newline "
        f"{latex_text(mmlu.SELF_EVAL_INSTRUCTION)} & Probability of ``Yes'', from a softmax over the logits of Yes and No \\\\",
        "\\addlinespace",
        f"Stated confidence & Second turn, after the model's own answer letter: \\newline {latex_text(mmlu.CONFIDENCE_PROMPT)} & "
        "The number in the reply, divided by 100 \\\\",
    ]
    write_table("tab_prompts.tex", "@{}p{0.17\\linewidth}p{0.50\\linewidth}p{0.27\\linewidth}@{}",
                "Method & What the model is asked & Confidence \\\\", lines)

# Validity checks: accuracy on both splits, how much of the next-token probability falls on the tokens we read,
# and how many stated-confidence replies had no number
def validity_table(models, val_rows, test_rows):
    lines = []
    for model in models:
        val, test = val_rows[model], test_rows[model]
        lines.append(f"{short(model)} & {pct(np.mean([row['correct'] for row in val]))} & {pct(np.mean([row['correct'] for row in test]))} & "
                     f"{pct(np.mean([row['letter_mass'] for row in test]))} & {pct(np.mean([row['yes_no_mass'] for row in test]))} & "
                     f"{sum(row['stated_confidence'] is None for row in test)} \\\\")
    write_table("tab_validity.tex", "lccccc",
                "Model & Val. acc. (\\%) & Test acc. (\\%) & On A--D (\\%) & On Yes/No (\\%) & Replies without a number \\\\", lines)

# Main results: one line per model and method, before and after isotonic recalibration.
# `table` is results_table.csv: (model, method, confidence version) -> its line
def main_table(models, table):
    lines = []
    for model in models:
        for i, name in enumerate(METHODS.values()):
            raw, isotonic = table[(model, name, "raw")], table[(model, name, "isotonic")]
            # the model name and its accuracy are written once, spanning the 3 lines of the model
            start = f"\\multirow{{3}}{{*}}{{{short(model)}}} & \\multirow{{3}}{{*}}{{{pct(float(raw['accuracy']))}}}" if i == 0 else " &"
            cells = [name, f"{float(raw['mean_confidence']):.3f}"]
            for row in [raw, isotonic]:
                cells.append(f"{float(row['ece']):.3f} {{\\scriptsize[{float(row['ece_ci_low']):.3f}, {float(row['ece_ci_high']):.3f}]}}")
            cells += [f"{float(raw['brier']):.3f}", f"{float(isotonic['brier']):.3f}", f"{float(raw['auroc']):.3f}"]
            lines.append(start + " & " + " & ".join(cells) + " \\\\")
        if model != models[-1]:
            lines.append("\\midrule")
    header = (" & & & & \\multicolumn{2}{c}{ECE [95\\% interval]} & \\multicolumn{2}{c}{Brier} & \\\\\n"
              "\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
              "Model & Acc. (\\%) & Method & Mean conf. & raw & recalibrated & raw & recalibrated & AUROC \\\\")
    write_table("tab_main.tex", "llllccccc", header, lines)

# Temperature scaling against isotonic regression, for token probability (the only method with letter logits)
def temperature_table(models, table, val_rows):
    lines = []
    for model in models:
        logits = np.array([row["letter_logits"] for row in val_rows[model]])
        gold = np.array([row["gold"] for row in val_rows[model]])
        T = fit_temperature(logits, gold) # fitted on validation, as in analyze.py
        raw, temperature, isotonic = [table[(model, "Token probability", version)] for version in ["raw", "temperature", "isotonic"]]
        lines.append(f"{short(model)} & {T:.2f} & {float(raw['ece']):.3f} & {float(temperature['ece']):.3f} & {float(isotonic['ece']):.3f} & "
                     f"{float(raw['auroc']):.3f} & {float(temperature['auroc']):.3f} & {float(isotonic['auroc']):.3f} \\\\")
    header = (" & & \\multicolumn{3}{c}{ECE} & \\multicolumn{3}{c}{AUROC} \\\\\n"
              "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n"
              "Model & $T$ & raw & temperature & isotonic & raw & temperature & isotonic \\\\")
    write_table("tab_temperature.tex", "lccccccc", header, lines)

# Answering only above a confidence threshold: share of questions answered / accuracy on them,
# using the confidences after isotonic recalibration
def thresholds_table(models, results):
    lines = []
    for model in models:
        for i, (key, name) in enumerate(METHODS.items()):
            cells = [f"\\multirow{{3}}{{*}}{{{short(model)}}}" if i == 0 else "", name]
            for threshold in THRESHOLDS:
                answered, answered_accuracy = threshold_stats(results[model][key]["isotonic"], results[model][key]["correct"], threshold)
                cells.append(f"{pct(answered)} / {pct(answered_accuracy)}" if answered > 0 else "0.0 / --")
            lines.append(" & ".join(cells) + " \\\\")
        if model != models[-1]:
            lines.append("\\midrule")
    header = "Model & Method & " + " & ".join(f"confidence $\\geq$ {threshold}" for threshold in THRESHOLDS) + " \\\\"
    write_table("tab_thresholds.tex", "ll" + "c" * len(THRESHOLDS), header, lines)

# What the models reply when asked for a confidence: share of test questions with each reply,
# and (in brackets) the accuracy on those questions
def replies_table(models, test_rows):
    lines = []
    for model in models:
        rows = test_rows[model]
        # the reply as a whole number from 0 to 100, or None when the reply had no number
        replies = [None if row["stated_confidence"] is None else round(100 * row["stated_confidence"]) for row in rows]
        cells = [short(model)]
        for value in REPLIES + ["other"]:
            correct = [row["correct"] for row, reply in zip(rows, replies) if (reply == value if value != "other" else reply not in REPLIES)]
            if not correct:
                cells.append("--")
            elif len(correct) / len(rows) < 0.0005: # too few questions for the share or the accuracy to mean anything
                cells.append("$<$0.1")
            else:
                cells.append(f"{pct(len(correct) / len(rows))} ({pct(np.mean(correct))})")
        cells.append(str(len(set(replies))))
        lines.append(" & ".join(cells) + " \\\\")
    header = "Model & " + " & ".join(f"``{value}''" for value in REPLIES) + " & other & Different replies \\\\"
    write_table("tab_replies.tex", "l" + "c" * (len(REPLIES) + 2), header, lines)

# Which letter the models answer with, against how often each letter is the correct answer
def letters_table(models, test_rows):
    n = len(test_rows[models[0]])
    gold = collections.Counter(row["gold_letter"] for row in test_rows[models[0]])
    lines = ["Correct answer & " + " & ".join(pct(gold[letter] / n) for letter in mmlu.LETTERS) + " \\\\", "\\midrule"]
    for model in models:
        predicted = collections.Counter(row["predicted_letter"] for row in test_rows[model])
        lines.append(f"{short(model)} & " + " & ".join(pct(predicted[letter] / n) for letter in mmlu.LETTERS) + " \\\\")
    write_table("tab_letters.tex", "lcccc", " & " + " & ".join(mmlu.LETTERS) + " \\\\", lines)

# Subject categories, for token probability after isotonic recalibration: accuracy, and the gap
# (mean confidence minus accuracy, in points; above 0 means still overconfident in that category)
def categories_table(models, test_rows, results):
    categories = np.array([category_of(row["subject"]) for row in test_rows[models[0]]])
    lines = []
    for category in list(mmlu.CATEGORIES) + ["All"]:
        in_category = np.ones(len(categories), dtype=bool) if category == "All" else categories == category
        cells = [category, str(in_category.sum())]
        for model in models:
            correct = results[model]["token_confidence"]["correct"][in_category]
            conf = results[model]["token_confidence"]["isotonic"][in_category]
            cells += [pct(correct.mean()), f"{100 * (conf.mean() - correct.mean()):+.1f}"]
        if category == "All":
            lines.append("\\midrule")
        lines.append(" & ".join(cells) + " \\\\")
    header = (" & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{short(model)}}}" for model in models) + " \\\\\n"
              + "".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(models))) + "\n"
              + "Category & Questions & " + " & ".join("Acc. (\\%) & Gap" for _ in models) + " \\\\")
    write_table("tab_categories.tex", "lc" + "cc" * len(models), header, lines)

#===================================================
# Write every table
#===================================================
with open(os.path.join(OUTPUT_DIR, "results_table.csv")) as f:
    table = {(row["model"], row["method"], row["confidence"]): row for row in csv.DictReader(f)}
models = [model for model in MODELS if (model, "Token probability", "raw") in table]
val_rows = {model: load_rows(f"{model}_validation_predictions.jsonl") for model in models}
test_rows = {model: load_rows(f"{model}_test_predictions.jsonl") for model in models}
results = {model: analyze_model(model) for model in models} # test confidences before and after recalibration

prompts_table()
validity_table(models, val_rows, test_rows)
main_table(models, table)
temperature_table(models, table, val_rows)
thresholds_table(models, results)
replies_table(models, test_rows)
letters_table(models, test_rows)
categories_table(models, test_rows, results)
