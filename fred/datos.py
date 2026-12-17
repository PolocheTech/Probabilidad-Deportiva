"""Carga y limpieza de datos: partidos jugados, próximos partidos y datos manuales.

Regla de este módulo: cada función recibe lo que necesita y devuelve un DataFrame.
Nada de variables globales, nada de print: así se puede usar desde el cuaderno,
desde actualizar.py o desde la página de Gradio.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Partidos jugados
# ---------------------------------------------------------------------------
def leer_fuentes(fuentes: list[str]) -> pd.DataFrame:
    """Lee y une los CSV de football-data (URL o rutas locales)."""
    tablas = []
    for fuente in fuentes:
        tabla = pd.read_csv(fuente, encoding="utf-8-sig")
        log.info("Leído %s (%d filas)", fuente, len(tabla))
        tablas.append(tabla)
    return pd.concat(tablas, ignore_index=True)


def limpiar(crudo: pd.DataFrame) -> pd.DataFrame:
    """Renombra columnas al español, convierte fechas, ordena y crea partido_id."""
    columnas = config.COLUMNAS
    df = crudo[[c for c in columnas if c in crudo.columns]].rename(columns=columnas).copy()
    df = df.dropna(subset=["local", "visitante"])
    for col in columnas.values():           # Columnas que no vengan en el CSV quedan vacías
        if col not in df.columns:
            df[col] = np.nan
    df["liga"] = df["liga"].fillna("desconocida")
    df["hora"] = df["hora"].fillna("15:00").astype(str)
    df["fecha"] = pd.to_datetime(df["fecha"], dayfirst=True)
    df = df.drop_duplicates(subset=["fecha", "local", "visitante"])
    df = df.sort_values(["fecha", "hora", "local"]).reset_index(drop=True)
    df["partido_id"] = np.arange(len(df))
    return df


def cargar_partidos(fuentes: list[str] | None = None) -> pd.DataFrame:
    """Punto de entrada: lee las fuentes (por defecto las de config) y las limpia."""
    partidos = limpiar(leer_fuentes(fuentes or config.FUENTES))
    log.info("%d partidos desde %s hasta %s", len(partidos),
            partidos.fecha.min().date(), partidos.fecha.max().date())
    return partidos


def lista_equipos(partidos: pd.DataFrame) -> list[str]:
    """Todos los equipos que aparecen como local o visitante, en orden alfabético."""
    return sorted(set(partidos.local) | set(partidos.visitante))


# ---------------------------------------------------------------------------
# Próximos partidos (fixtures.csv)
# ---------------------------------------------------------------------------
def leer_proximos(fuente: str | None = None, liga: str | None = None) -> pd.DataFrame:
    """Lee fixtures.csv y devuelve solo los partidos de la liga pedida.

    Columnas: fecha, hora, local, visitante, cuota_local, cuota_empate, cuota_visitante.
    """
    crudo = pd.read_csv(fuente or config.URL_PROXIMOS, encoding="utf-8-sig")
    crudo = crudo[crudo["Div"] == (liga or config.LIGA)]

    def columna(nombre, por_defecto=np.nan):
        return crudo[nombre] if nombre in crudo.columns else por_defecto

    return pd.DataFrame({
        "fecha": pd.to_datetime(crudo["Date"], dayfirst=True),
        "hora": columna("Time", "15:00"),
        "local": crudo["HomeTeam"],
        "visitante": crudo["AwayTeam"],
        "cuota_local": columna("B365H"),
        "cuota_empate": columna("B365D"),
        "cuota_visitante": columna("B365A"),
    }).sort_values(["fecha", "hora"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Datos manuales: valor de plantilla, bajas clave y cambios tácticos
# ---------------------------------------------------------------------------
def filas_por_equipo(partidos: pd.DataFrame) -> pd.DataFrame:
    """Dos filas por partido (una por equipo) con fecha, equipo y rival."""
    local = partidos[["fecha", "local", "visitante"]].rename(columns={"local": "equipo", "visitante": "rival"})
    visita = partidos[["fecha", "visitante", "local"]].rename(columns={"visitante": "equipo", "local": "rival"})
    return pd.concat([local, visita]).sort_values(["fecha", "equipo"]).reset_index(drop=True)


def cargar_manuales(partidos: pd.DataFrame, carpeta: Path | str | None = None):
    """Lee valor_equipos.csv y eventos_partidos.csv. Si faltan filas, las agrega vacías y guarda.

    Los eventos se identifican por (fecha, equipo), no por partido_id, porque partido_id
    cambia cuando llegan partidos nuevos; la fecha y el equipo nunca cambian.
    Devuelve (valores, eventos).
    """
    carpeta = Path(carpeta or config.CARPETA_MANUALES)
    carpeta.mkdir(parents=True, exist_ok=True)

    # --- valor_equipos.csv: una fila por equipo ---
    ruta_valores = carpeta / "valor_equipos.csv"
    if ruta_valores.exists():
        valores = pd.read_csv(ruta_valores)
    else:
        valores = pd.DataFrame({"equipo": pd.Series(dtype=str), "valor_millones": pd.Series(dtype=float)})
    faltan = sorted(set(lista_equipos(partidos)) - set(valores.equipo))
    if faltan:
        valores = pd.concat([valores, pd.DataFrame({"equipo": faltan, "valor_millones": np.nan})], ignore_index=True)
        valores.to_csv(ruta_valores, index=False)
        log.info("Agregados %d equipos a %s", len(faltan), ruta_valores.name)

    # --- eventos_partidos.csv: una fila por equipo y partido ---
    ruta_eventos = carpeta / "eventos_partidos.csv"
    base = filas_por_equipo(partidos)
    if ruta_eventos.exists():
        eventos = pd.read_csv(ruta_eventos, parse_dates=["fecha"])
        nuevas = base.merge(eventos[["fecha", "equipo"]], on=["fecha", "equipo"], how="left", indicator=True)
        nuevas = nuevas[nuevas["_merge"] == "left_only"].drop(columns="_merge")
    else:
        eventos, nuevas = None, base
    if len(nuevas):
        nuevas = nuevas.assign(bajas_clave=0, cambio_tactico=0, notas="")
        eventos = nuevas if eventos is None else pd.concat([eventos, nuevas], ignore_index=True)
        eventos = eventos.sort_values(["fecha", "equipo"]).reset_index(drop=True)
        eventos.to_csv(ruta_eventos, index=False)
        log.info("Agregadas %d filas a %s", len(nuevas), ruta_eventos.name)

    eventos[["bajas_clave", "cambio_tactico"]] = eventos[["bajas_clave", "cambio_tactico"]].fillna(0)
    return valores, eventos
