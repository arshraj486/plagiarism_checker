"""Term-frequency vectors and the linear algebra on them, written from scratch.

A document is a *sparse* vector: {dimension_index: count}. Only non-zero entries are
stored, so the dot product of two documents costs O(min(nnz_u, nnz_v)).
"""
import math


def term_frequency(tokens, vocabulary) -> dict:
    """Build the TF vector of a token list. `vocabulary` is a Trie (term -> index)."""
    vec = {}
    for tok in tokens:
        idx = vocabulary.get(tok)
        if idx is not None:
            vec[idx] = vec.get(idx, 0) + 1
    return vec


def dot(u: dict, v: dict) -> float:
    """Inner product <u, v> = sum_i u_i * v_i."""
    if len(u) > len(v):
        u, v = v, u
    return float(sum(c * v[i] for i, c in u.items() if i in v))


def norm(u: dict) -> float:
    """Euclidean norm ||u|| = sqrt(<u, u>)."""
    return math.sqrt(sum(c * c for c in u.values()))


def cosine_similarity(u: dict, v: dict) -> float:
    """cos(theta) = <u, v> / (||u|| * ||v||). Returns 0.0 if either vector is the zero vector."""
    nu, nv = norm(u), norm(v)
    if nu == 0.0 or nv == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot(u, v) / (nu * nv)))


def angle_degrees(cosine: float) -> float:
    """Angle between two vectors in degrees (0 = same direction, 90 = orthogonal)."""
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def is_orthogonal(u: dict, v: dict, tol: float = 1e-9) -> bool:
    """True when <u, v> = 0 (documents share no vocabulary at all)."""
    return abs(dot(u, v)) <= tol


def nearly_orthogonal(u: dict, v: dict, eps: float = 0.1) -> bool:
    """True when cos(theta) < eps, i.e. the angle is within asin(eps) of 90 degrees."""
    return cosine_similarity(u, v) < eps


def shared_terms(u: dict, v: dict) -> list:
    """Dimension indices that are non-zero in both vectors (the support of the dot product)."""
    return sorted(i for i in u if i in v)
