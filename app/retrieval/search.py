import json
from app.ingest.pdf import MODEL , cur
from chat import askgemini
from pathlib import Path
import time


def search_query(question: str, k: int = 5) -> list[dict]:
    pass
    #  embed = MODEL.encode(question)
    #  search_query = """
    #     SELECT content,file_name ,page ,
    #     1 - (embedding <=> %(embed)s) AS distance 
    #     FROM chunks
    #     ORDER BY distance DESC
    #     LIMIT 5

    #     """
    #  cur.execute(search_query, {"embed": embed})
    #  rows = cur.fetchall()
    #  results = []
    #  for content, file_name, page, distance in rows:
    #     results.append({
    #         "content": content,
    #         "file_name": file_name,
    #         "page": page,
    #         "distance": distance
    #     })
    # return results