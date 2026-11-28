"""SQLite storage: runs, documents, terms, vectors and similarity_scores."""
import os
import sqlite3

DEFAULT_DB = os.environ.get(
    "PLAGIARISM_DB",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "plagiarism.db"),
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    n_documents   INTEGER NOT NULL,
    vocab_size    INTEGER NOT NULL,
    matrix_error  REAL                      -- max |A^T A  -  pairwise cosine| (self-check)
);
CREATE TABLE IF NOT EXISTS documents (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id    INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    position  INTEGER NOT NULL,             -- column index in the term-document matrix
    name      TEXT NOT NULL,
    text      TEXT NOT NULL,
    n_words   INTEGER NOT NULL,             -- tokens kept after cleaning
    norm      REAL NOT NULL                 -- Euclidean norm of the TF vector
);
CREATE TABLE IF NOT EXISTS terms (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id    INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    idx       INTEGER NOT NULL,             -- dimension index (row in the matrix)
    term      TEXT NOT NULL,
    doc_freq  INTEGER NOT NULL,
    total_tf  INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS vectors (        -- sparse TF vectors: only non-zero entries
    run_id    INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    doc_id    INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    term_idx  INTEGER NOT NULL,
    tf        INTEGER NOT NULL,
    PRIMARY KEY (doc_id, term_idx)
);
CREATE TABLE IF NOT EXISTS similarity_scores (
    run_id     INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    doc_a      INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    doc_b      INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    dot        REAL NOT NULL,
    cosine     REAL NOT NULL,
    angle_deg  REAL NOT NULL,
    PRIMARY KEY (run_id, doc_a, doc_b)
);
CREATE INDEX IF NOT EXISTS idx_docs_run   ON documents(run_id);
CREATE INDEX IF NOT EXISTS idx_terms_run  ON terms(run_id);
CREATE INDEX IF NOT EXISTS idx_scores_cos ON similarity_scores(run_id, cosine DESC);
"""


def connect(path: str = None) -> sqlite3.Connection:
    path = path or DEFAULT_DB
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def list_runs(conn):
    rows = conn.execute(
        "SELECT id, created_at, n_documents, vocab_size, matrix_error FROM runs ORDER BY id DESC"
    ).fetchall()
    return [dict(r) for r in rows]


def get_run(conn, run_id: int):
    row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    return dict(row) if row else None


def get_documents(conn, run_id: int):
    rows = conn.execute(
        "SELECT id, position, name, n_words, norm FROM documents WHERE run_id = ? ORDER BY position",
        (run_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_document_text(conn, run_id: int, position: int):
    row = conn.execute(
        "SELECT name, text FROM documents WHERE run_id = ? AND position = ?", (run_id, position)
    ).fetchone()
    return dict(row) if row else None


def get_matrix(conn, run_id: int):
    """Rebuild the full N x N similarity matrix from the stored scores."""
    docs = get_documents(conn, run_id)
    pos = {d["id"]: d["position"] for d in docs}
    n = len(docs)
    S = [[0.0] * n for _ in range(n)]
    for d in docs:
        S[d["position"]][d["position"]] = 1.0 if d["norm"] > 0 else 0.0
    rows = conn.execute(
        "SELECT doc_a, doc_b, cosine FROM similarity_scores WHERE run_id = ?", (run_id,)
    ).fetchall()
    for r in rows:
        i, j = pos[r["doc_a"]], pos[r["doc_b"]]
        S[i][j] = S[j][i] = r["cosine"]
    return docs, S


def get_pair_scores(conn, run_id: int):
    """Every stored pair as (position_a, position_b, dot, cosine, angle)."""
    docs = get_documents(conn, run_id)
    pos = {d["id"]: d["position"] for d in docs}
    rows = conn.execute(
        "SELECT doc_a, doc_b, dot, cosine, angle_deg FROM similarity_scores WHERE run_id = ?",
        (run_id,),
    ).fetchall()
    return [(pos[r["doc_a"]], pos[r["doc_b"]], r["dot"], r["cosine"], r["angle_deg"]) for r in rows]


def get_vector(conn, run_id: int, position: int) -> dict:
    rows = conn.execute(
        """SELECT v.term_idx, v.tf FROM vectors v JOIN documents d ON d.id = v.doc_id
           WHERE d.run_id = ? AND d.position = ?""",
        (run_id, position),
    ).fetchall()
    return {r["term_idx"]: r["tf"] for r in rows}


def get_terms(conn, run_id: int, indices):
    indices = list(indices)
    if not indices:
        return {}
    marks = ",".join("?" * len(indices))
    rows = conn.execute(
        f"SELECT idx, term FROM terms WHERE run_id = ? AND idx IN ({marks})", [run_id, *indices]
    ).fetchall()
    return {r["idx"]: r["term"] for r in rows}


def delete_run(conn, run_id: int):
    conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
    conn.commit()
