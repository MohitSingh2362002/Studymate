from app.agent.searchAgent import run_agent
import json
from pathlib import Path
import time

BASE_DIR = Path(__file__).resolve().parent.parent.parent
EVAL_PATH = BASE_DIR / "app/eval/cases.jsonl"
OUT_PATH = BASE_DIR / "app/eval/run_001.jsonl"

def load_question():
    questions = []
    with open(EVAL_PATH , "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            questions.append(json.loads(line))
    return questions

# def evaluate():
#     questions = load_question()
#     for question in questions:
#         response = run_agent(question["question"])

#         print("result is:\n", json.dumps(response, indent=2))

def evaluate():
    questions = load_question()
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for idx, question in enumerate(questions):
            response = run_agent(question["question"])
            record = {
                "id": question["id"],
                "question": question["question"],
                **(response or {"error": "max steps reached"}),
            }
            f.write(json.dumps(record) + "\n")
            f.flush()
            if idx < len(questions) - 1:
                time.sleep(2)


# answer ,tools called with arguments, sources, seconds and tokens


if __name__ == "__main__":
    evaluate()