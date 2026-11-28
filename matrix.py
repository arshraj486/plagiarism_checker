"""Matrix form of the similarity computation.

Let A be the V x N term-document matrix (column j = TF vector of document j).
Normalise every column to unit length -> A_hat. Then

        S = A_hat^T  A_hat          (N x N),   S[i][j] = cos(theta_ij)

so *all* pairwise cosines come from a single matrix product.
"""
import numpy as np

from .vectors import cosine_similarity


def term_document_matrix(tf_vectors, vocab_size: int) -> np.ndarray:
    A = np.zeros((vocab_size, len(tf_vectors)), dtype=float)
    for j, vec in enumerate(tf_vectors):
        for i, c in vec.items():
            A[i, j] = c
    return A


def normalise_columns(A: np.ndarray) -> np.ndarray:
    """Divide each column by its Euclidean norm (zero columns stay zero)."""
    norms = np.sqrt((A * A).sum(axis=0))
    safe = np.where(norms == 0.0, 1.0, norms)
    return A / safe


def similarity_matrix(A: np.ndarray) -> np.ndarray:
    """S = A_hat^T A_hat, clipped to [0, 1] to remove floating-point noise."""
    A_hat = normalise_columns(A)
    S = A_hat.T @ A_hat
    return np.clip(S, 0.0, 1.0)


def similarity_matrix_pure(tf_vectors) -> list:
    """Same matrix computed pair-by-pair with the from-scratch functions (for verification)."""
    n = len(tf_vectors)
    S = [[0.0] * n for _ in range(n)]
    for i in range(n):
        S[i][i] = 1.0 if tf_vectors[i] else 0.0
        for j in range(i + 1, n):
            S[i][j] = S[j][i] = cosine_similarity(tf_vectors[i], tf_vectors[j])
    return S
