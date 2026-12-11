"""pgvector storage and retrieval of clause chunks.

Claude has no embeddings endpoint, so chunks are embedded locally with fastembed
(BAAI/bge-small-en-v1.5, 384-d, ONNX, CPU). Retrieval is hybrid: vector
similarity plus Postgres full-text rank, fused with reciprocal rank fusion,
because contract questions often hinge on exact defined terms ("Good Reason").
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from . import config
from .clauses import Contract, chunks

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS contracts (
    contract_id text PRIMARY KEY,
    company text, contract_type text, url text, meta jsonb
);
CREATE TABLE IF NOT EXISTS clauses (
    clause_id text PRIMARY KEY,
    contract_id text REFERENCES contracts ON DELETE CASCADE,
    label text, heading text, body text, ord int
);
CREATE TABLE IF NOT EXISTS chunks (
    id bigserial PRIMARY KEY,
    clause_id text REFERENCES clauses ON DELETE CASCADE,
    contract_id text,
    content text,
    embedding vector({config.EMBED_DIM}),
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_emb_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_contract_idx ON chunks (contract_id);
"""


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(config.EMBED_MODEL)


def embed(texts: list[str], query: bool = False) -> np.ndarray:
    m = _embedder()
    if query:
        return np.array(list(m.query_embed(texts)))
    return np.array(list(m.passage_embed(texts)))


def connect() -> psycopg.Connection:
    conn = psycopg.connect(config.DATABASE_URL, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def init_db(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)


def index_contract(conn: psycopg.Connection, c: Contract) -> int:
    m = c.meta
    with conn.transaction():
        conn.execute("DELETE FROM contracts WHERE contract_id = %s", (c.contract_id,))
        conn.execute(
            "INSERT INTO contracts VALUES (%s, %s, %s, %s, %s::jsonb)",
            (c.contract_id, m.get("company"), m.get("contract_type"), m.get("url"), psycopg.types.json.Json(m)),
        )
        rows = []
        for i, cl in enumerate(c.clauses):
            conn.execute(
                "INSERT INTO clauses VALUES (%s, %s, %s, %s, %s, %s)",
                (cl.clause_id, c.contract_id, cl.label, cl.heading, cl.text, i),
            )
            rows += [(cl.clause_id, ch) for ch in chunks(cl)]
        vecs = embed([r[1] for r in rows])
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (clause_id, contract_id, content, embedding) VALUES (%s, %s, %s, %s)",
                [(cid, c.contract_id, txt, v) for (cid, txt), v in zip(rows, vecs)],
            )
    return len(rows)


def retrieve(conn: psycopg.Connection, question: str, contract_id: str | None, k: int = config.TOP_K) -> list[dict]:
    """Return top-k distinct clauses (full text), best first."""
    qv = embed([question], query=True)[0]
    where = "WHERE contract_id = %(cid)s" if contract_id else ""
    params = {"qv": qv, "q": question, "cid": contract_id, "n": k * 5}
    vec = conn.execute(
        f"SELECT clause_id FROM chunks {where} ORDER BY embedding <=> %(qv)s LIMIT %(n)s", params
    ).fetchall()
    kw_where = f"{where} {'AND' if where else 'WHERE'} tsv @@ websearch_to_tsquery('english', %(q)s)"
    kw = conn.execute(
        f"SELECT clause_id FROM chunks {kw_where} "
        f"ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('english', %(q)s)) DESC LIMIT %(n)s", params
    ).fetchall()
    # Keyword search with every word ANDed is often empty; fall back to OR-ed terms.
    if not kw:
        terms = " OR ".join(w for w in question.replace('"', " ").split() if len(w) > 3)
        if terms:
            params["q"] = terms
            kw = conn.execute(
                f"SELECT clause_id FROM chunks {kw_where} "
                f"ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('english', %(q)s)) DESC LIMIT %(n)s", params
            ).fetchall()
    scores: dict[str, float] = {}
    for ranked in (vec, kw):
        seen = set()
        for rank, (cid,) in enumerate(ranked):
            if cid in seen:
                continue
            seen.add(cid)
            scores[cid] = scores.get(cid, 0) + 1 / (60 + rank)
    top = sorted(scores, key=scores.get, reverse=True)[:k]
    if not top:
        return []
    rows = conn.execute(
        "SELECT clause_id, heading, body FROM clauses WHERE clause_id = ANY(%s)", (top,)
    ).fetchall()
    by_id = {r[0]: {"clause_id": r[0], "heading": r[1], "text": r[2]} for r in rows}
    return [by_id[c] for c in top if c in by_id]
