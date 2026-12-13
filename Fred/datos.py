import io, os, json, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import poisson
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)


# ---------- CONFIGURACIÓN (cambia aquí) ----------
# Puedes poner varios CSV (varias temporadas o ligas de football-data.co.uk).
FUENTES = [
    "https://raw.githubusercontent.com/PolocheTech/Probabilidad-Deportiva/main/datos-partidos/premier-league1.csv",
]
DESCARGAR_CLIMA = True     # Necesita internet (Open-Meteo, gratis y sin clave)
PARTIDOS_FORMA = 5         # Ventana de "forma reciente"
MINIMO_PARTIDOS_PREVIOS = 3  # Para entrenar, cada equipo debe llevar al menos estos partidos
PROPORCION_ENTRENAMIENTO = 0.75  # El 75 % más antiguo entrena, el 25 % más reciente evalúa
ZONA_HORARIA = "Europe/London"   # Zona horaria de las horas del CSV
MAX_GOLES = 10             # Tamaño de la matriz de marcadores (0..9)

[pd.read_csv(io.BytesIO(contenido), encoding="utf-8-sig") for contenido in subidos.values()]
[pd.read_csv(fuente, encoding="utf-8-sig") for fuente in FUENTES]

COLUMNAS = {
    "Div": "liga", "Date": "fecha", "Time": "hora",
    "HomeTeam": "local", "AwayTeam": "visitante",
    "FTHG": "goles_local", "FTAG": "goles_visitante", "FTR": "resultado",
    "HS": "tiros_local", "AS": "tiros_visitante",
    "HST": "tiros_puerta_local", "AST": "tiros_puerta_visitante",
    "HC": "esquinas_local", "AC": "esquinas_visitante",
    "HR": "rojas_local", "AR": "rojas_visitante",
    "B365H": "cuota_local", "B365D": "cuota_empate", "B365A": "cuota_visitante",
}

def limpiar(crudo):
    df = crudo[[c for c in COLUMNAS if c in crudo.columns]].rename(columns=COLUMNAS).copy()
    df = df.dropna(subset=["local", "visitante"])
    for col in COLUMNAS.values():          # Columnas que no vengan en el CSV quedan vacías
        if col not in df.columns:
            df[col] = np.nan
    df["liga"] = df["liga"].fillna("desconocida")
    df["hora"] = df["hora"].fillna("15:00")
    df["fecha"] = pd.to_datetime(df["fecha"], dayfirst=True)
    df = df.sort_values(["fecha", "hora"]).reset_index(drop=True)
    df["partido_id"] = np.arange(len(df))
    return df

partidos = limpiar(pd.concat(leer_fuentes(), ignore_index=True))
print(f"{len(partidos)} partidos desde {partidos.fecha.min():%Y-%m-%d} hasta {partidos.fecha.max():%Y-%m-%d}")
print("Equipos:", ", ".join(sorted(set(partidos.local) | set(partidos.visitante))))
partidos.head()