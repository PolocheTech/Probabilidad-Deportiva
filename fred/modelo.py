"""Modelo de regresión de Poisson: aprende de los datos cuánto pesa cada rasgo.

    log(λ) = b0 + b1·x1 + b2·x2 + ...

Cada fila es "un equipo atacando a un rival" y el objetivo son los goles que marcó.
"""
import logging
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .probabilidades import matriz_marcadores, probabilidades_1x2

log = logging.getLogger(__name__)


@dataclass
class ModeloFred:
    """Todo lo que hace falta para predecir: la tubería entrenada y cómo se entrenó."""
    tuberia: Pipeline
    rasgos: list[str]
    tipo: str                      # "completo" o "simple"
    alpha: float
    efecto_roja: dict = field(default_factory=lambda: {"favor": 1.0, "contra": 1.0})
    entrenado_hasta: str = ""

    def goles_esperados(self, filas: pd.DataFrame) -> np.ndarray:
        return self.tuberia.predict(filas[self.rasgos])

    def pesos(self) -> pd.Series:
        """exp(peso): cuánto se multiplican los goles esperados por +1 desviación estándar."""
        return pd.Series(np.exp(self.tuberia[-1].coef_), index=self.rasgos).sort_values()


# ---------------------------------------------------------------------------
# Piezas
# ---------------------------------------------------------------------------
def crear_tuberia(alpha: float = 0.5) -> Pipeline:
    """Rellenar vacíos con la mediana → estandarizar → regresión de Poisson."""
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                            PoissonRegressor(alpha=alpha, max_iter=1000))


def rasgos_utiles(tabla: pd.DataFrame, candidatos: list[str]) -> list[str]:
    """Descarta rasgos constantes (por ejemplo bajas_clave mientras esté todo en 0) o casi vacíos.

    Un rasgo con muy pocos datos es peligroso: al rellenar el resto con la mediana su desviación
    queda diminuta, y al estandarizar los partidos nuevos salen valores enormes (ver xG, que
    solo existe desde 2026/27).
    """
    return [c for c in candidatos if c in tabla
            and tabla[c].notna().mean() >= config.COBERTURA_MINIMA
            and tabla[c].nunique(dropna=True) > 1]


def filas_aptas(datos_equipo: pd.DataFrame, minimo: int = config.MINIMO_PARTIDOS_PREVIOS) -> pd.DataFrame:
    """Partidos jugados donde ambos equipos ya tienen historia suficiente."""
    return datos_equipo[(datos_equipo.partidos_previos >= minimo)
                        & (datos_equipo.partidos_previos_rival >= minimo)
                        & datos_equipo.goles_favor.notna()].sort_values("fecha")


def elegir_alpha(tabla: pd.DataFrame, rasgos: list[str]) -> tuple[float, float]:
    """Validación cruzada TEMPORAL: siempre entrena con el pasado y valida con lo que sigue.

    Devuelve (mejor alpha, desviación de Poisson en validación). Menor desviación = mejor.
    """
    tabla = tabla.sort_values("fecha")
    busqueda = GridSearchCV(crear_tuberia(), {"poissonregressor__alpha": list(config.ALPHAS)},
                            cv=TimeSeriesSplit(n_splits=4), scoring="neg_mean_poisson_deviance")
    busqueda.fit(tabla[rasgos], tabla.goles_favor)
    return busqueda.best_params_["poissonregressor__alpha"], -busqueda.best_score_


def efecto_expulsion(datos_equipo: pd.DataFrame) -> dict:
    """Cuánto cambian los goles de un equipo que sufre una expulsión (escenario aproximado)."""
    jugados = datos_equipo[datos_equipo.goles_favor.notna()]
    con_roja = jugados[jugados.rojas > 0]
    if con_roja.empty:
        return {"favor": 1.0, "contra": 1.0, "casos": 0}
    return {"favor": con_roja.goles_favor.mean() / jugados.goles_favor.mean(),
            "contra": con_roja.goles_contra.mean() / jugados.goles_contra.mean(),
            "casos": int(len(con_roja))}


# ---------------------------------------------------------------------------
# Evaluación honesta (entrena con el pasado, mide en partidos que no vio)
# ---------------------------------------------------------------------------
def probabilidades_de_prueba(tuberia: Pipeline, rasgos: list[str], prueba: pd.DataFrame) -> pd.DataFrame:
    """Para cada partido de prueba: p_local, p_empate, p_visitante."""
    prueba = prueba.assign(lambda_=tuberia.predict(prueba[rasgos]))
    loc = prueba[prueba.es_local == 1].set_index("partido_id")["lambda_"]
    vis = prueba[prueba.es_local == 0].set_index("partido_id")["lambda_"]
    comunes = loc.index.intersection(vis.index)
    filas = [dict(zip(["p_local", "p_empate", "p_visitante"],
                        probabilidades_1x2(matriz_marcadores(loc[pid], vis[pid]))), partido_id=pid)
            for pid in comunes]
    return pd.DataFrame(filas)


def metricas(probabilidades: np.ndarray, resultado: pd.Series) -> dict:
    """Pérdida logarítmica y Brier (más bajo = mejor) y % de acierto."""
    real = np.column_stack([resultado == "H", resultado == "D", resultado == "A"]).astype(float)
    p = np.clip(probabilidades, 1e-12, 1)
    return {"perdida_log": float(-np.mean(np.sum(real * np.log(p), axis=1))),
            "brier": float(np.mean(np.sum((p - real) ** 2, axis=1))),
            "acierto_%": float(100 * np.mean(p.argmax(axis=1) == real.argmax(axis=1))),
            "partidos": int(len(real))}


def comparar_modelos(datos_equipo: pd.DataFrame, partidos: pd.DataFrame,
                    proporcion: float = config.PROPORCION_ENTRENAMIENTO) -> pd.DataFrame:
    """Tabla de métricas: Fred completo, Fred simple, referencia ingenua y Bet365."""
    aptas = filas_aptas(datos_equipo)
    fechas = np.sort(aptas.fecha.unique())
    corte = fechas[int(len(fechas) * proporcion)]
    entrenamiento, prueba = aptas[aptas.fecha < corte], aptas[aptas.fecha >= corte]
    log.info("Evaluación: %d filas de entrenamiento, %d de prueba (corte %s)",
            len(entrenamiento), len(prueba), pd.Timestamp(corte).date())

    resultados = {}
    for nombre, candidatos in [("Fred completo", config.RASGOS_MODELO), ("Fred simple", config.RASGOS_SIMPLES)]:
        rasgos = rasgos_utiles(entrenamiento, candidatos)
        alpha, _ = elegir_alpha(entrenamiento, rasgos)
        tuberia = crear_tuberia(alpha).fit(entrenamiento[rasgos], entrenamiento.goles_favor)
        prob = probabilidades_de_prueba(tuberia, rasgos, prueba).merge(partidos, on="partido_id")
        resultados[nombre] = metricas(prob[["p_local", "p_empate", "p_visitante"]].values, prob.resultado)

    reales = partidos[partidos.partido_id.isin(prob.partido_id)]
    frecuencias = (partidos[partidos.fecha < corte].resultado
                    .value_counts(normalize=True).reindex(["H", "D", "A"]).fillna(0).values)
    resultados["Referencia ingenua"] = metricas(np.tile(frecuencias, (len(reales), 1)), reales.resultado)
    cuotas = reales[["cuota_local", "cuota_empate", "cuota_visitante"]]
    if cuotas.notna().all().all():
        implicitas = 1 / cuotas.values
        resultados["Bet365"] = metricas(implicitas / implicitas.sum(axis=1, keepdims=True), reales.resultado)
    return pd.DataFrame(resultados).T


# ---------------------------------------------------------------------------
# Modelo final, guardar y cargar
# ---------------------------------------------------------------------------
def entrenar_modelo_final(datos_equipo: pd.DataFrame, tipo: str = "auto") -> ModeloFred:
    """Entrena con TODOS los partidos aptos. tipo = "auto", "completo" o "simple".

    En "auto" gana el que tenga menor desviación en validación cruzada temporal.
    """
    aptas = filas_aptas(datos_equipo)
    opciones = {}
    for nombre, candidatos in [("completo", config.RASGOS_MODELO), ("simple", config.RASGOS_SIMPLES)]:
        if tipo in ("auto", nombre):
            rasgos = rasgos_utiles(aptas, candidatos)
            alpha, desviacion = elegir_alpha(aptas, rasgos)
            opciones[nombre] = (rasgos, alpha, desviacion)
            log.info("Modelo %s: %d rasgos, alpha=%s, desviación=%.4f", nombre, len(rasgos), alpha, desviacion)

    elegido = min(opciones, key=lambda n: opciones[n][2])
    rasgos, alpha, _ = opciones[elegido]
    tuberia = crear_tuberia(alpha).fit(aptas[rasgos], aptas.goles_favor)
    log.info("Modelo final: %s", elegido)
    return ModeloFred(tuberia=tuberia, rasgos=rasgos, tipo=elegido, alpha=alpha,
                        efecto_roja=efecto_expulsion(datos_equipo),
                        entrenado_hasta=str(aptas.fecha.max().date()))


def guardar_modelo(modelo: ModeloFred, ruta: Path | str) -> None:
    joblib.dump(modelo, ruta)


def cargar_modelo(ruta: Path | str) -> ModeloFred:
    return joblib.load(ruta)
