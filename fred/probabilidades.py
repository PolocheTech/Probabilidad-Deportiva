"""Del par de goles esperados (λ local, λ visitante) a todas las probabilidades del partido."""
import numpy as np
from scipy.stats import poisson

from . import config


def matriz_marcadores(lambda_local: float, lambda_visitante: float, max_goles: int = config.MAX_GOLES) -> np.ndarray:
    """matriz[i, j] = P(local marca i y visitante marca j), suponiendo Poisson independientes."""
    goles = np.arange(max_goles)
    matriz = np.outer(poisson.pmf(goles, lambda_local), poisson.pmf(goles, lambda_visitante))
    return matriz / matriz.sum()   # repartimos la pequeña probabilidad de 10 o más goles


def probabilidades_1x2(matriz: np.ndarray) -> tuple[float, float, float]:
    """(gana local, empate, gana visitante): debajo, sobre y encima de la diagonal."""
    return float(np.tril(matriz, -1).sum()), float(np.trace(matriz)), float(np.triu(matriz, 1).sum())


def resumen_mercados(matriz: np.ndarray, cuantos_marcadores: int = 5) -> dict:
    """Todos los mercados que calculamos a partir de la matriz."""
    p_local, p_empate, p_visitante = probabilidades_1x2(matriz)
    n = matriz.shape[0]
    total_goles = np.add.outer(np.arange(n), np.arange(n))
    orden = np.argsort(matriz, axis=None)[::-1][:cuantos_marcadores]
    marcadores = [(int(i), int(j), float(matriz[i, j])) for i, j in zip(*np.unravel_index(orden, matriz.shape))]
    return {
        "p_local": p_local, "p_empate": p_empate, "p_visitante": p_visitante,
        "p_mas_25": float(matriz[total_goles >= 3].sum()),
        "p_ambos_marcan": float(matriz[1:, 1:].sum()),
        "marcadores": marcadores,
    }
