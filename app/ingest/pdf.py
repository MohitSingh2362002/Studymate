import pymupdf
import os
from sentence_transformers import SentenceTransformer
import numpy as np
import psycopg2
from pgvector.psycopg2 import register_vector
from pathlib import Path

con = psycopg2.connect(
    host="localhost",
    port=5435,
    dbname="postgres",
    user="postgres",
    password="chalkutte",
)

cur = con.cursor()
cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
con.commit()
register_vector(con)


MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def pdf_loader(doc, file_name: str):
    pages = []
    for page_number, page in enumerate(doc):

        # Extract text
        text = page.get_text()
        if text.strip():
            pages.append({
                "page_number": page_number + 1,
                "text": text
            })
        # print("document page number", page_number+1)
        # print("Document first 200 chars:", text[:200])

        # Extract embedded images
        images = page.get_images(full=True)

        for image_idx, img in enumerate(images):

            xref = img[0]

            try:
                image_data = doc.extract_image(xref)

                image_bytes = image_data["image"]
                extension = image_data["ext"]

                image_filename = (
                    f"{file_name}_page_{page_number + 1}_img_{image_idx + 1}.{extension}"
                )

                image_path = os.path.join(
                    "./INGEST/images",
                    image_filename
                )

                with open(image_path, "wb") as f:
                    f.write(image_bytes)

            except Exception as e:
                print(f"Failed to extract image {xref}: {e}")
                continue
    return pages



def chunking(text:str,chunk_size: int = 150 , overlap: int = 30 ):
    word = text.split()
    step = chunk_size- overlap
    chunk= []

    for start in range(0,len(word),step):
        end = start +chunk_size
        chunk.append(" ".join(word[start:end]))
        if end >= len(word):
            break
            
    return chunk



def embedding(all_chunks):
    chunk_text = [c["chunks"] for c in all_chunks]
    embeds = MODEL.encode(chunk_text)
    return embeds

def storing_to_pgvector(all_chunks,embeds):
    pass
    
    
    
    


def main():
    cur.execute("""CREATE TABLE IF NOT EXISTS chunks (
    id SERIAL PRIMARY KEY,
    file_name TEXT,
    page INTEGER,
    content TEXT,
    embedding VECTOR(384));""")
    pdf_files = sorted(Path("./DATA").glob("*.pdf"))
    for pdf_path in pdf_files:
        file_name = pdf_path.name
        with pymupdf.open(pdf_path) as doc:
            pages = pdf_loader(doc, file_name)
        all_chunks = []
        for page in pages:
            for chunk_text in chunking(page["text"]):
                all_chunks.append({
                    "file_name":file_name,
                    "page_number": page["page_number"],
                    "chunks": chunk_text
                })
        print("Total extracted chunks:", len(all_chunks))
        embeds = embedding(all_chunks)
    

        cur.execute("DELETE FROM chunks WHERE file_name = %s", (file_name,))

        rows = []
        for i, chunks in enumerate(all_chunks):
                rows.append(
                    (chunks["file_name"],
                    chunks["page_number"],
                    chunks["chunks"],
                    embeds[i].tolist()
                ))

        
        cur.executemany(
            """
            INSERT INTO chunks (file_name,page , content , embedding) VALUES(%s, %s , %s ,%s);
            """,
            rows
    
            )
        con.commit()
    print("Embeddings shape:", embeds.shape)  



if __name__ == "__main__":
    main()

