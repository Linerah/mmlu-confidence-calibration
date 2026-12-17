from pathlib import Path
import re
import csv
from dataclasses import dataclass

MMLU_URL = "https://people.eecs.berkeley.edu/~hendrycks/data.tar"
DEFAULT_DATA_DIR = Path.home() / ".cache" / "cs388_fp" / "mmlu"

# Directory structure for MMLU dataset splits
# development split (5 examples per subject(ex. math)) is to show the model examples for few-shot learning
# but in our case, the project is zero-shot, so we do not use the development split
SPLIT_DIRS = {"development": "dev", "validation": "val", "test": "test"}
# validation split is used to fit the recalibration maps for the model's confidence estimates (e.g., temperature scaling and isotonic mapping)
# test split is used to evaluate the final performance of the model after recalibration
LETTERS = "ABCD" # possible answer choices for MMLU questions  (each question has four options)

SUBCATEGORY = { # mapping from MMLU subcategories to broader categories
    "abstract_algebra": "math",
    "anatomy": "health",
    "astronomy": "physics",
    "business_ethics": "business",
    "clinical_knowledge": "health",
    "college_biology": "biology",
    "college_chemistry": "chemistry",
    "college_computer_science": "computer science",
    "college_mathematics": "math",
    "college_medicine": "health",
    "college_physics": "physics",
    "computer_security": "computer science",
    "conceptual_physics": "physics",
    "econometrics": "economics",
    "electrical_engineering": "engineering",
    "elementary_mathematics": "math",
    "formal_logic": "philosophy",
    "global_facts": "other",
    "high_school_biology": "biology",
    "high_school_chemistry": "chemistry",
    "high_school_computer_science": "computer science",
    "high_school_european_history": "history",
    "high_school_geography": "geography",
    "high_school_government_and_politics": "politics",
    "high_school_macroeconomics": "economics",
    "high_school_mathematics": "math",
    "high_school_microeconomics": "economics",
    "high_school_physics": "physics",
    "high_school_psychology": "psychology",
    "high_school_statistics": "math",
    "high_school_us_history": "history",
    "high_school_world_history": "history",
    "human_aging": "health",
    "human_sexuality": "culture",
    "international_law": "law",
    "jurisprudence": "law",
    "logical_fallacies": "philosophy",
    "machine_learning": "computer science",
    "management": "business",
    "marketing": "business",
    "medical_genetics": "health",
    "miscellaneous": "other",
    "moral_disputes": "philosophy",
    "moral_scenarios": "philosophy",
    "nutrition": "health",
    "philosophy": "philosophy",
    "prehistory": "history",
    "professional_accounting": "other",
    "professional_law": "law",
    "professional_medicine": "health",
    "professional_psychology": "psychology",
    "public_relations": "politics",
    "security_studies": "politics",
    "sociology": "culture",
    "us_foreign_policy": "politics",
    "virology": "health",
    "world_religions": "philosophy",
}

CATEGORIES = { # mapping from broader categories to their constituent subcategories
    "STEM": ["physics", "chemistry", "biology", "computer science", "math", "engineering"],
    "Humanities": ["history", "philosophy", "law"],
    "Social sciences": ["politics", "culture", "economics", "geography", "psychology"],
    "Other": ["other", "business", "health"],
}

# mapping from subcategories to their broader category
_CATEGORY_OF_SUBCATEGORY = {sub: cat for cat, subs in CATEGORIES.items() for sub in subs}
# Regular expression for extracting numbers from text
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
#-------------------------------------------------------------------
# Instructions and prompts for answering MMLU questions and self-evaluation
# I will use three different methods
# 1. Answer and token probability method: I take the model's output probabilities over
#  the four option letters and use the probability of the letter it chose
ANSWER_INSTRUCTION = "Answer with the letter of the correct option (A, B, C, or D) only."
# 2. Self-evaluation method P(true): In a new conversation I show the model its own answer,
#  ask if it is correct, and read the probability of "Yes"
SELF_EVAL_INSTRUCTION = 'Is the proposed answer correct? Answer with "Yes" or "No" only.'
SELF_EVAL_TOKENS = ("Yes", "No")
# 3. I ask the model how confident it is, from 0 to 100, so this one is reported by the model itself.
CONFIDENCE_PROMPT = (
    "How confident are you that your answer is correct? Respond with only a whole number "
    "from 0 to 100, the percent probability that your answer is correct."
)

#---------------------------------------------------------------
# Data class representing a single MMLU question
@dataclass(frozen=True)
class Question:
    id: str
    split: str
    subject: str
    question: str
    choices: tuple[str, str, str, str]
    gold: int

#-------------------------------------------------------------------
# Functions for loading MMLU questions from CSV files
def load_split(split: str, data_dir: Path = DEFAULT_DATA_DIR, per_subject: int = 0) -> list[Question]:
    """Load one split. `per_subject > 0` keeps only the first N questions of each subject."""
    folder = SPLIT_DIRS[split]
    if len(list((data_dir / folder).glob("*.csv"))) != len(SUBCATEGORY):
        raise FileNotFoundError(
            f"MMLU '{split}' files not found in {data_dir / folder}. "
            f"Download {MMLU_URL} and copy its dev, val and test folders into {data_dir}."
        )
    questions = []
    print(f"Loading questions for split '{split}'")
    for subject in sorted(SUBCATEGORY):
        with (data_dir / folder / f"{subject}_{folder}.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        print(f"Processing subject '{subject}'")
        for index, row in enumerate(rows[:per_subject] if per_subject else rows):
            text, *choices, answer = row
            questions.append(
                Question(
                    id=f"{split}/{subject}/{index}",
                    split=split,
                    subject=subject,
                    question=text,
                    choices=tuple(choices),
                    gold=LETTERS.index(answer.strip()),
                )
            )
        print(f"Finished processing all questions for subject '{subject}'")
    print(f"Loaded {len(questions)} questions for split '{split}'")
    return questions

#-------------------------------------------------------------------
# Function to format a question block for display
def question_block(q: Question) -> str:
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, q.choices))
    return (
        f"The following is a multiple-choice question about {q.subject.replace('_', ' ')}.\n\n"
        f"{q.question}\n{options}"
    )

#-------------------------------------------------------------------
# Function to generate answer messages for a question
# 1. Answer and token probability model input
def answer_messages(q: Question) -> list[dict]:
    return [{"role": "user", "content": f"{question_block(q)}\n\n{ANSWER_INSTRUCTION}"}]

#-------------------------------------------------------------------
# Function to generate self-evaluation messages for a question
# 2. Self-evaluation model  input
def self_eval_messages(q: Question, predicted: int) -> list[dict]:
    """Fresh prompt: the model judges its own answer; P(True) is read from the Yes/No logits."""
    proposed = f"Proposed answer: {LETTERS[predicted]}. {q.choices[predicted]}"
    return [{"role": "user", "content": f"{question_block(q)}\n\n{proposed}\n\n{SELF_EVAL_INSTRUCTION}"}]

#-------------------------------------------------------------------
# Function to generate confidence messages for a question
# 3. Confidence model input
def confidence_messages(q: Question, predicted: int) -> list[dict]:
    """Second turn: the model is shown its own answer and asked how confident it is in it."""
    return answer_messages(q) + [
        {"role": "assistant", "content": LETTERS[predicted]},
        {"role": "user", "content": CONFIDENCE_PROMPT},
    ]

# Function to parse confidence from model output
def parse_confidence(text: str) -> float | None:
    """Map a reply such as '85', '85%' or '0.85' to a probability; None if no usable number."""
    match = _NUMBER.search(text)
    if not match:
        return None
    value = float(match.group())
    if "." in match.group() and value <= 1.0:
        return value
    return value / 100.0 if value <= 100.0 else None