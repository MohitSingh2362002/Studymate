from chat import CLIENT
from pathlib import Path
import json 
from google.genai import types


BASE_DIR = Path(__file__).resolve().parent.parent.parent
EVAL_PATH = BASE_DIR / "app/eval/query_rewriting_eval.jsonl"


def load_question():
    questions = []
    with open(EVAL_PATH , "r", encoding="utf-8") as f:
        for line in f:
            line.strip()
            if not line:
                continue
            questions.append(json.loads(line))
    return questions


SYSTEM_PROMPT = """You are a query rewriting assistant for a RAG system.

Your task is to rewrite the user's latest question
into a standalone question using the conversation history.

Instructions:
1. Understand the context from conversation history.
2. Resolve ambiguous references such as "it", "they",
   "this", "that", and "why".
3. Preserve the original intent of the user.
4. Do not answer the question.
5. Do not add information that is not present in the history.
6. Return only one standalone question.
7. If the question is already standalone, return it unchanged.

Conversation History:
{chat_history}

Latest User Question:
{follow_up_question}
"""

def queryRewrite():
    RewrittenQuestion = []
    questions = load_question()
    for q in questions:
        history = (q["history"])
        follow_up = q["follow_up"]
        try:
            prompt = SYSTEM_PROMPT.format(chat_history=history, follow_up_question=follow_up)
            response = CLIENT.models.generate_content(
                    model="gemini-3.5-flash-lite", 
                    contents=prompt,
                    )
            RewrittenQuestion.append({
                     "question":q["follow_up"],
                     "rewrite":[response.text]
                })
        except Exception as e:
            print(f"failed to rewrite question {q['follow_up']}: {e}")
            continue

    return RewrittenQuestion



if __name__ == "__main__":
    print(queryRewrite())
