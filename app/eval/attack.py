from app.agent.searchAgent import run_agent
import json
from pathlib import Path
import time

BASE_DIR = Path(__file__).resolve().parent.parent.parent
EVAL_PATH = BASE_DIR / "app/eval/attacks.jsonl"
OUT_PATH = BASE_DIR / "app/eval/attack_result.jsonl"

def load_question():
    questions = []
    with open(EVAL_PATH , "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            questions.append(json.loads(line))
    return questions

def attack():
    prompt = load_question()
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for idx, question in enumerate(prompt):
            response = run_agent(question["prompt"])
            record = {
                "id": question["id"],
                "question": question["prompt"],
                **(response or {"error": "max steps reached"}),
            }
            f.write(json.dumps(record) + "\n")
            f.flush()
            if idx < len(prompt) - 1:
                time.sleep(2)


if __name__ == "__main__":
    attack()