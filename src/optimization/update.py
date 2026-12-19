import numpy as np


def max_variance(Q: np.ndarray) -> float:
    """Наибольшая дисперсия положения пункта σx² + σy² по ковариационной матрице Q."""
    d = np.diag(Q)
    return float((d[0::2] + d[1::2]).max())


def posterior(Q0: np.ndarray, G: np.ndarray, w: float, idx: list[int]) -> np.ndarray:
    """Q после добавления измерений-строк G[idx] с весом w (формула Вудбери)."""
    if not idx:
        return Q0
    QG = Q0 @ G[idx].T
    S = np.eye(len(idx)) / w + G[idx] @ QG
    return Q0 - QG @ np.linalg.solve(S, QG.T)


def candidate_variances(Q: np.ndarray, G: np.ndarray, w: float) -> np.ndarray:
    """Наибольшая дисперсия положения пункта после добавления каждого кандидата (строки G) по отдельности.

    Для одного измерения Q' = Q − w·q·qᵀ / (1 + w·gᵀq), q = Q·g, поэтому достаточно диагонали: O(n) на кандидата.
    """
    QG = Q @ G.T
    s = np.einsum("ij,ji->i", G, QG)
    d = np.diag(Q)
    gain = w * (QG[0::2] ** 2 + QG[1::2] ** 2) / (1 + w * s)
    return ((d[0::2] + d[1::2])[:, None] - gain).max(axis=0)
