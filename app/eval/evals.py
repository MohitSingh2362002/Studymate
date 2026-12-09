from app.retrieval.combineSearch import combine_search_results
from app.retrieval.search import search_query
from app.retrieval.keyword_search import keyword_search

import json
from pathlib import Path
import time

BASE_DIR = Path(__file__).resolve().parent.parent.parent
EVAL_PATH = BASE_DIR / "app/eval/keyword_search_evaluation.jsonl"


def load_question():
    questions = []
    with open(EVAL_PATH , "r", encoding="utf-8") as f:
        for line in f:
            line.strip()
            if not line:
                continue
            questions.append(json.loads(line))
    return questions



def evaluate():
    
    questions = load_question()
    hit = 0
    total = len(questions)
    score = 0
    times = []
    for items in questions:
        question_id= items["id"]
        question= items["question"]
        expected_file = items["relevant_file"]
        expected_page = int(items["relevant_page"])

        t0 = time.perf_counter()
        rows = combine_search_results(question, k=20)



        times.append(time.perf_counter()-t0)
        
        rank = None


        for idx ,row in enumerate(rows):
            if row["file_name"] == expected_file and row["page"] == expected_page:
                rank = idx+1
                break
        
        found = any(
            row["file_name"] == expected_file and row["page"] == expected_page
            for row in rows
        )
        if found:
            hit += 1
            score += (1/rank)

        if not found:
            print(f"MISS {question_id}: expected {expected_file} p{expected_page}, "
                  f"got {[(r["file_name"], r["page"]) for r in rows]}")
        
    recall_at_5 = hit / total if total else 0
    score = score/total
    avg_time = sum(times)/total
   
    print("\n" + "=" * 45)
    print("RETRIEVAL EVALUATION RESULTS")
    print("=" * 45)

    print(f"Total Questions : {total}")
    print(f"Correct Hits    : {hit}")
    print(f"Misses          : {total - hit}")
    print(f"Recall@5        : {recall_at_5:.4f}")
    print(f"Recall@5 (%)    : {recall_at_5 * 100:.2f}%")
    print(f"MRR Score       : {score:.4f}")
    print(f"average_time====",f"{avg_time:.4f}")
    return recall_at_5


if __name__ == "__main__":
    evaluate()