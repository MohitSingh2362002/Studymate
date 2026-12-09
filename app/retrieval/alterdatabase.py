from app.ingest.pdf import cur ,con


def alter():
    cur.execute(
        """
        ALTER TABLE chunks 
        ADD COLUMN content_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED 
        """
    )

    con.commit()


def Index():
    cur.execute(
        """
       CREATE INDEX ON chunks USING GIN (content_tsv);
       """
    )

    con.commit()

if __name__ == "__main__":
    Index()