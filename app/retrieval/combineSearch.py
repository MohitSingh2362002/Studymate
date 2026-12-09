


from app.retrieval.reranker import rerank_documents
from app.retrieval.search import search_query
from app.retrieval.keyword_search import keyword_search


def combine_search_results(query:str, k : int = 20) :

    keyword_context = keyword_search(query,k)
    vector_context = search_query(query,k)



    scores ={}
    context=[]
    chunks= {}

    for idx , doc in enumerate(keyword_context,1):
        chunk_id = doc["id"]
        score = 1 / (k + idx)
        scores[chunk_id] = scores.get(chunk_id,0) + score
        chunks[chunk_id] = doc


    for idx , doc in enumerate(vector_context,1):
        chunk_id = doc["id"]
        score = 1 / (k + idx)
        scores[chunk_id] = scores.get(chunk_id,0) + score
        chunks[chunk_id] = doc

    ranked_chunks = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )


    for chunk_id, rrf_score in ranked_chunks:
        doc = chunks[chunk_id]
        context.append(
            {
                "id": doc["id"],
                "Content": doc["Content"],
                "file_name": doc["file_name"],
                "page": doc["page"],
                "distance": rrf_score,
            }
        )
    result = rerank_documents(query, context)
    return result
    
    



# if __name__ == "__main__":
#     query = "What is the capital of france"
#     context = [
#         {
#             "id": 1,
#             "Content": "The capital of France is Paris.",
#         },
#         {
#             "id": 2,
#             "Content": "The capital of Germany is Berlin.",
#         },
#     ]

#     result = combine_search_results(query, 2)
#     print(result)
   

if __name__ == "__main__" :
    result = combine_search_results("tokenization")
    print(result)