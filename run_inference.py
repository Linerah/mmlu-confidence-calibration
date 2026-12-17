from mmlu import answer_messages
import mmlu
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import torch
import json
import os
import sys

#1. Load the model (given on the command line, e.g. python run_inference.py Qwen/Qwen3.5-2B)
model_name = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.5-0.8B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to("cuda").eval()
#2. Token ids of the answer letters (A-D) and of Yes/No
letters = mmlu.LETTERS
letter_ids = tokenizer.convert_tokens_to_ids(list(letters))
yes_no_ids = tokenizer.convert_tokens_to_ids(list(mmlu.SELF_EVAL_TOKENS))

#3. Batching: run up to 16 prompts through the model at once instead of one at a time
BATCH_SIZE = 16
output_layer = model.get_output_embeddings() # the model's last layer: turns a hidden state into one logit per vocabulary token

# Turn each conversation into its list of token ids
def tokenize(conversations):
    return [tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)["input_ids"] for messages in conversations]

# Group the prompts that have the same number of tokens, so every batch is a full rectangle and needs no padding.
# Gives one batch at a time as (positions, input_ids): positions say which prompts are in the batch.
def same_length_batches(prompts, description):
    by_length = {} # number of tokens -> positions of the prompts with that many tokens
    for position, tokens in enumerate(prompts):
        by_length.setdefault(len(tokens), []).append(position)
    with tqdm(total=len(prompts), desc=description) as progress_bar:
        for positions in by_length.values():
            for start in range(0, len(positions), BATCH_SIZE):
                batch = positions[start:start + BATCH_SIZE]
                yield batch, torch.tensor([prompts[position] for position in batch], device="cuda")
                torch.cuda.empty_cache() # release this batch's GPU memory before the next batch, which has a different size
                progress_bar.update(len(batch))

# Forward pass for many conversations, looking at the given tokens (A-D or Yes/No) at the last position. Returns
#   logits: one row per conversation, in the same order as the conversations
#   mass:   the share of the model's whole next-token probability that falls on those tokens
#           (close to 1 means the model really wants to answer with one of them)
def last_position_logits(conversations, token_ids, description):
    prompts = tokenize(conversations)
    rows = [None] * len(prompts)
    masses = [None] * len(prompts)
    for positions, input_ids in same_length_batches(prompts, description):
        with torch.no_grad(): # forward pass
            # Hidden state at the last position only. model(...).logits would give a logit for every token of the
            # vocabulary at every position, which is too much memory for a batch of long prompts.
            hidden = model.base_model(input_ids=input_ids).last_hidden_state[:, -1]
            # Logits of only the tokens we need: the hidden state times those tokens' rows of the output layer.
            # Done in float32 because bfloat16 rounds logits near 30 to steps of 0.125, which makes letters tie.
            logits = hidden.to(torch.float32) @ output_layer.weight[token_ids].to(torch.float32).T
            # Probability of every vocabulary token at the last position, then the part that belongs to our tokens
            mass = torch.softmax(output_layer(hidden).to(torch.float32), dim=-1)[:, token_ids].sum(dim=-1)
        for position, row, share in zip(positions, logits.cpu(), mass.cpu()):
            rows[position] = row
            masses[position] = share
    return torch.stack(rows), torch.stack(masses)

# Text generation for many conversations (repeated forward pass, pick the top token each time). Returns the reply texts.
def generate_replies(conversations, description):
    prompts = tokenize(conversations)
    replies = [None] * len(prompts)
    for positions, input_ids in same_length_batches(prompts, description):
        with torch.no_grad():
            reply_ids = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), max_new_tokens=8, do_sample=False)
        texts = tokenizer.batch_decode(reply_ids[:, input_ids.shape[1]:], skip_special_tokens=True) # keep only the new tokens
        for position, text in zip(positions, texts):
            replies[position] = text
    return replies

#4. Run the three methods on every question of each split
for split in ["validation", "test"]:
    questions = mmlu.load_split(split)
    output_path = f"{model_name.split('/')[-1]}_{split}_predictions.jsonl"
    # Skip a split that already finished, so restarting after a crash does not redo it
    if os.path.exists(output_path):
        with open(output_path) as f:
            lines_done = len(f.readlines())
        if lines_done == len(questions):
            print(f"{output_path} already has all {lines_done} questions, skipping")
            continue
    # Answer and token probability:
    letter_logits, letter_mass = last_position_logits([answer_messages(q) for q in questions], letter_ids, f"{split}: answers")
    letter_probs = torch.softmax(letter_logits, dim=-1)
    predicted_indices = torch.argmax(letter_probs, dim=-1).tolist()
    # Self-evaluation: P(True)
    self_eval_conversations = [mmlu.self_eval_messages(q, predicted) for q, predicted in zip(questions, predicted_indices)]
    yes_no_logits, yes_no_mass = last_position_logits(self_eval_conversations, yes_no_ids, f"{split}: P(True)")
    yes_no_probs = torch.softmax(yes_no_logits, dim=-1)
    # Stated Confidence:
    confidence_conversations = [mmlu.confidence_messages(q, predicted) for q, predicted in zip(questions, predicted_indices)]
    replies = generate_replies(confidence_conversations, f"{split}: stated confidence")
    # Save one JSON line per question
    with open(output_path, "w") as f:
        for i, q in enumerate(questions):
            predicted_letter = letters[predicted_indices[i]]
            json_line = json.dumps({
                "question": q.question,
                "id": q.id,
                "subject": q.subject,
                "gold": q.gold,
                "gold_letter": letters[q.gold],
                "predicted_letter": predicted_letter,
                "correct": predicted_letter == letters[q.gold],
                "probabilities": {letters[j]: letter_probs[i, j].item() for j in range(len(letters))},
                "token_confidence": letter_probs[i].max().item(),
                "p_true": yes_no_probs[i, 0].item(), # Probability that the model believes its prediction is true P(Yes)
                "stated_confidence": mmlu.parse_confidence(replies[i]),
                "reply": replies[i], # the raw text the model wrote when asked for its confidence
                "letter_logits": letter_logits[i].tolist(),
                "yes_no_logits": yes_no_logits[i].tolist(),
                "letter_mass": letter_mass[i].item(), # share of the next-token probability on A-D
                "yes_no_mass": yes_no_mass[i].item(), # share of the next-token probability on Yes/No
            })
            f.write(json_line + "\n")