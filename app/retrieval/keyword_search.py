

from app.ingest.pdf import cur

def keyword_search(question: str , k : int) -> list[dict]:
    search_query = """
    SELECT id,content,file_name ,page,ts_rank(content_tsv , websearch_to_tsquery('english',%(query)s)) as distance FROM chunks
    WHERE content_tsv @@ websearch_to_tsquery('english',%(query)s)
    ORDER BY distance DESC
    LIMIT %(k)s;
    """
    try :
        context = []
        cur.execute(search_query, {"query": question, "k": k})
        chunks = cur.fetchall()

        for id,content , file_name , page ,distance in chunks:
            context.append(
            {
            "id" : id,
            "Content" : content,
            "file_name" : file_name,
            "page" : page,
            "distance" : distance
            }
        )
        return context
        
    except Exception as e :
        print(e)
        return None

if __name__ == "__main__":
    print(keyword_search("tokenization" , k=20))
