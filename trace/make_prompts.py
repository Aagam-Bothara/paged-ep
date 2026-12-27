from datasets import load_dataset
import random
import json
def load_math():
    ds = load_dataset("openai/gsm8k", "main", split="train")
    questions=[]
    for row in ds:
        questions.append(row["question"])
    return questions
def load_coding():
    ds=load_dataset("google-research-datasets/mbpp","full",split="test")
    texts=[]
    for row in ds:
        texts.append(row["text"])
    return texts
def load_chat():
    ds=load_dataset("OpenAssistant/oasst1",split="train")
    texts=[]
    for row in ds:
        if row["parent_id"] is None and row["role"] =="prompter" and row["lang"] =="en":
            texts.append(row["text"])
    return texts
def pick_and_split(prompts, n, seed):
    unique = list(dict.fromkeys(prompts))      # remove duplicates, keep order
    random.Random(seed).shuffle(unique)        # shuffle, same order every run
    assert len(unique) >= 2 * n, "not enough prompts"
    calibration = unique[:n]
    evaluation = unique[n:2*n] 
    return calibration, evaluation
with open("traces/prompts.jsonl", "w") as f:
    for name, load in [("math", load_math), ("coding", load_coding), ("chat", load_chat)]:
        calibration, evaluation = pick_and_split(load(), n=200, seed=0)
        for text in calibration:
            row = {"domain": name, "split": "calibration", "prompt": text}
            f.write(json.dumps(row) + "\n")
        for text in evaluation:
            row={"domain":name,"split":"eval","prompt":text}
            f.write(json.dumps(row)+"\n")
