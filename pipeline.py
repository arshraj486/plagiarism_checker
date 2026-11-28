"""End-to-end analysis: clean -> vocabulary (trie) -> TF vectors -> A^T A -> database."""
from core.matrix import similarity_matrix, similarity_matrix_pure, term_document_matrix
from core.textproc import clean_tokens
from core.trie import Trie
from core.vectors import angle_degrees, dot, norm, term_frequency
import db

MIN_DOCUMENTS = 30


class AnalysisError(ValueError):
    pass


def analyze(conn, documents, min_documents: int = MIN_DOCUMENTS, verify: bool = True) -> int:
    """Analyse [(name, text), ...], store everything and return the new run id."""
    if len(documents) < min_documents:
        raise AnalysisError(
            f"At least {min_documents} text files are required; received {len(documents)}."
        )
    names = _unique_names([n for n, _ in documents])

    # 1. clean text
    token_lists = [clean_tokens(text) for _, text in documents]
    empty = [names[i] for i, t in enumerate(token_lists) if not t]
    if empty:
        raise AnalysisError("These files contain no usable words: " + ", ".join(empty[:5]))

    # 2. vocabulary in a trie (one dimension per distinct word) + document frequency
    vocab = Trie()
    doc_freq = {}
    for tokens in token_lists:
        seen = set()
        for tok in tokens:
            seen.add(vocab.insert(tok))
        for idx in seen:
            doc_freq[idx] = doc_freq.get(idx, 0) + 1

    # 3. term-frequency vector of each document (sparse dict)
    tf = [term_frequency(tokens, vocab) for tokens in token_lists]
    norms = [norm(v) for v in tf]

    # 4. all pairwise cosines from ONE matrix product  S = A_hat^T A_hat
    A = term_document_matrix(tf, len(vocab))
    S = similarity_matrix(A)

    # 5. self-check against the pair-by-pair from-scratch implementation
    matrix_error = None
    if verify:
        P = similarity_matrix_pure(tf)
        matrix_error = max(abs(S[i][j] - P[i][j]) for i in range(len(tf)) for j in range(len(tf)))

    # 6. store
    n = len(tf)
    with conn:
        run_id = conn.execute(
            "INSERT INTO runs (n_documents, vocab_size, matrix_error) VALUES (?, ?, ?)",
            (n, len(vocab), matrix_error),
        ).lastrowid
        doc_ids = []
        for i, (name, text) in enumerate(documents):
            doc_ids.append(conn.execute(
                "INSERT INTO documents (run_id, position, name, text, n_words, norm) VALUES (?,?,?,?,?,?)",
                (run_id, i, names[i], text, len(token_lists[i]), norms[i]),
            ).lastrowid)
        conn.executemany(
            "INSERT INTO terms (run_id, idx, term, doc_freq, total_tf) VALUES (?,?,?,?,?)",
            [(run_id, idx, term, doc_freq[idx], count) for term, idx, count in vocab.items()],
        )
        conn.executemany(
            "INSERT INTO vectors (run_id, doc_id, term_idx, tf) VALUES (?,?,?,?)",
            [(run_id, doc_ids[j], idx, c) for j, vec in enumerate(tf) for idx, c in vec.items()],
        )
        scores = []
        for i in range(n):
            for j in range(i + 1, n):
                cos = float(S[i, j])
                scores.append((run_id, doc_ids[i], doc_ids[j], dot(tf[i], tf[j]), cos, angle_degrees(cos)))
        conn.executemany(
            "INSERT INTO similarity_scores (run_id, doc_a, doc_b, dot, cosine, angle_deg) VALUES (?,?,?,?,?,?)",
            scores,
        )
    return run_id


def _unique_names(names):
    seen, out = {}, []
    for name in names:
        if name in seen:
            seen[name] += 1
            stem, dot_, ext = name.rpartition(".")
            out.append(f"{stem}_{seen[name]}.{ext}" if dot_ else f"{name}_{seen[name]}")
        else:
            seen[name] = 1
            out.append(name)
    return out


def orthogonality_report(conn, run_id: int, eps: float = 0.1) -> dict:
    """Demonstrate that unrelated documents are (nearly) orthogonal."""
    docs = db.get_documents(conn, run_id)
    pairs = db.get_pair_scores(conn, run_id)
    if not pairs:
        return {}
    cos = sorted(p[3] for p in pairs)
    exact = [p for p in pairs if p[2] == 0]
    near = [p for p in pairs if p[3] < eps]
    bins = [0] * 9                                   # 0-10, 10-20, ... 80-90 degrees
    for p in pairs:
        bins[min(8, int(p[4] // 10))] += 1
    lowest = sorted(pairs, key=lambda p: (p[3], p[0], p[1]))[:10]
    top = lowest[0]
    u, v = db.get_vector(conn, run_id, top[0]), db.get_vector(conn, run_id, top[1])
    common = sorted(set(u) & set(v))
    terms = db.get_terms(conn, run_id, common)
    return {
        "eps": eps,
        "pairs_total": len(pairs),
        "pairs_exactly_orthogonal": len(exact),
        "pairs_nearly_orthogonal": len(near),
        "share_nearly_orthogonal": round(len(near) / len(pairs), 4),
        "min_cosine": cos[0],
        "median_cosine": cos[len(cos) // 2],
        "mean_cosine": sum(cos) / len(cos),
        "angle_histogram": bins,
        "most_orthogonal": [
            {"a": docs[p[0]]["name"], "b": docs[p[1]]["name"], "dot": p[2],
             "cosine": p[3], "angle_deg": p[4]} for p in lowest
        ],
        "example": {
            "a": docs[top[0]]["name"], "b": docs[top[1]]["name"], "dot": top[2],
            "cosine": top[3], "angle_deg": top[4],
            "shared_terms": [terms[i] for i in common if i in terms],
            "terms_a": len(u), "terms_b": len(v),
        },
    }
