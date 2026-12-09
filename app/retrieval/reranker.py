from sentence_transformers import CrossEncoder

MODEL = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

def rerank_documents(query: str, chunks: list[dict]) -> list[dict]:
    
    scores= {}
    pairs = []
    for chunk in chunks:
        pairs.append([query, chunk["Content"]])

    chunk_scores = MODEL.predict(pairs)
    for i in range(len(chunks)):
        scores[chunks[i]["id"]] = float(chunk_scores[i])

    ranked = sorted(
        chunks,
        key=lambda x: scores[x["id"]],
        reverse=True
    )[:5]
    

    for chunks in ranked:
        chunks["rerank_score"] = scores[chunks["id"]]
    return ranked


if __name__ == "__main__":
    rerank_documents(
        query="What is the capital of France?",
        chunks=[
            {
                "chunkId": 1,
                "content": "The capital of France is Paris."
            },
            {
                "chunkId": 2,
                "content": "The capital of Germany is Berlin."
            }
        ]
    )
    