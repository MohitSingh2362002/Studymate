import json
from app.ingest.pdf import MODEL , cur
from chat import askgemini
from pathlib import Path
import time



Question =[
    "What is tokenization",
    "what is model embeddings",
    "What is tool calling",
    "What are golden datasets",
    "What is prompt injection"
]


BASE_DIR = Path(__file__).resolve().parent.parent.parent
EVAL_PATH = BASE_DIR / "app/eval/questions.jsonl"


def load_question():
    questions = []
    with open(EVAL_PATH , "r", encoding="utf-8") as f:
        for line in f:
            line.strip()
            if not line:
                continue
            questions.append(json.loads(line))
    return questions


def main():

    for query in Question:
        embed = MODEL.encode(query)
        search_query = """
        SELECT content,file_name ,page ,
        1 - (embedding <=> %(embed)s) AS distance 
        FROM chunks
        ORDER BY distance DESC
        LIMIT 5

        """
        cur.execute(search_query, {"embed": embed})
        rows = cur.fetchall()
        context = []
        for content , file_name , page ,distance in rows:
            context.append(
                f"File : {file_name},\nPage : {page},\nDistance: {distance:.4f}\nContent : {content}\n"
            )


        PROMPT = f"""
        Context information is below:
        ---------------------
        {", \n".join(context)}
        ---------------------
        Based on the context information and not prior knowledge, answer the query.
        Query: {query}
        """
        
        ans = askgemini(prompt = PROMPT)
        if ans:
           print(ans[0])

    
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
        embed = MODEL.encode(question)
        search_query = """
        SELECT content,file_name ,page ,
        1 - (embedding <=> %(embed)s) AS distance 
        FROM chunks
        ORDER BY distance DESC
        LIMIT 5

        """
        cur.execute(search_query, {"embed": embed})
        rows = cur.fetchall()
        times.append(time.perf_counter()-t0)
        # context = []
        # # for content , file_name , page ,distance in rows:
        # #     context.append(
        # #         f"File : {file_name},\nPage : {page},\nDistance: {distance:.4f}\nContent : {content}\n"
        # #     )
        # for row in rows:
        #     print("\n",row[1])
        #     print(row[2])
        
        rank = None

        for idx ,row in enumerate(rows):
            if row[1] == expected_file and row[2] == expected_page:
                rank = idx+1
                break
        
        found = any(
            row[1] == expected_file and row[2] == expected_page
            for row in rows
        )
        if found:
            hit += 1
            score += (1/rank)

        if not found:
            print(f"MISS {question_id}: expected {expected_file} p{expected_page}, "
                  f"got {[(r[1], r[2]) for r in rows]}")
        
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