from app.retrieval.search import search_query
from app.ingest.pdf import MODEL , cur
from chat import askgemini




Question =[
    "What is tokenization",
    "what is India's capital",
    "What is tool calling",
    "What are golden datasets",
    "What is prompt injection"
]


def Retrieval():

    for query in Question:
        context = search_query(query, k=5)

        PROMPT = f"""
        Context information is below:
        ---------------------
        {context}
        ---------------------
        Based on the context information and not prior knowledge, answer the query.
        Query: {query}
        """
        
        ans = askgemini(prompt = PROMPT)
        if ans:
           print(ans[0])
  

    


if __name__ == "__main__":
    Retrieval()