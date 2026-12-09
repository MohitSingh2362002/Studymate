import json
from app.ingest.pdf import MODEL , cur
from chat import askgemini
from pathlib import Path
import time


def search_query(question: str, k: int) -> list[dict]:
     embed = MODEL.encode(question)
     search_query = """
        SELECT id,content,file_name ,page ,
        1 - (embedding <=> %(embed)s) AS distance 
        FROM chunks
        ORDER BY distance DESC
        LIMIT %(k)s

        """
     cur.execute(search_query, {"embed": embed, "k" : k})
     rows = cur.fetchall()
     context = []
     for id ,content , file_name , page ,distance in rows:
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
