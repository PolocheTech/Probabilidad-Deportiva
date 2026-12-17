"""Clima de los partidos con Open-Meteo (gratis, sin clave).

- clima_de_partidos: clima histórico de cada partido jugado (una consulta por estadio).
- pronostico_partido: pronóstico para un partido futuro (hasta 16 días adelante).
"""
import logging
import time

import numpy as np
import pandas as pd
import requests

from . import config

log = logging.getLogger(__name__)
COLUMNAS_CLIMA = list(config.VARIABLES_CLIMA.values())


def consultar_open_meteo(lat: float, lon: float, inicio, fin, pronostico: bool = False) -> pd.DataFrame:
    """Clima hora por hora entre dos fechas. Devuelve columnas: momento + COLUMNAS_CLIMA."""
    url = ("https://api.open-meteo.com/v1/forecast" if pronostico
            else "https://archive-api.open-meteo.com/v1/archive")
    parametros = {
        "latitude": lat, "longitude": lon,
        "start_date": pd.Timestamp(inicio).strftime("%Y-%m-%d"),
        "end_date": pd.Timestamp(fin).strftime("%Y-%m-%d"),
        "hourly": ",".join(config.VARIABLES_CLIMA), "timezone": config.ZONA_HORARIA,
    }
    respuesta = requests.get(url, params=parametros, timeout=30)
    respuesta.raise_for_status()
    tabla = pd.DataFrame(respuesta.json()["hourly"]).rename(columns=config.VARIABLES_CLIMA)
    tabla["momento"] = pd.to_datetime(tabla.pop("time"))
    return tabla


def momento_partido(fecha, hora) -> pd.Timestamp:
    """Fecha + hora del partido, redondeada a la hora en punto."""
    return (pd.Timestamp(fecha).normalize() + pd.to_timedelta(f"{hora}:00")).floor("h")


def clima_vacio(partidos: pd.DataFrame) -> pd.DataFrame:
    return partidos[["partido_id"]].assign(**{c: np.nan for c in COLUMNAS_CLIMA})


def clima_de_partidos(partidos: pd.DataFrame, descargar: bool = True) -> pd.DataFrame:
    """Devuelve partido_id + temperatura, lluvia_mm, viento_kmh (vacíos si no hay datos)."""
    if not descargar:
        log.info("Clima desactivado")
        return clima_vacio(partidos)

    limite = pd.Timestamp.today().normalize() - pd.Timedelta(days=6)  # el archivo va ~5 días atrasado
    trozos = []
    for equipo, grupo in partidos[partidos.fecha <= limite].groupby("local"):
        if equipo not in config.ESTADIOS:
            log.warning("Sin coordenadas para %s: agrégalo a ESTADIOS en config.py", equipo)
            continue
        try:
            horas = consultar_open_meteo(*config.ESTADIOS[equipo], grupo.fecha.min(), grupo.fecha.max())
        except Exception as error:  # sin internet, API caída, etc.: seguimos sin clima
            log.warning("No pude descargar el clima de %s: %s", equipo, error)
            continue
        momentos = [momento_partido(f, h) for f, h in zip(grupo.fecha, grupo.hora)]
        cruce = pd.DataFrame({"partido_id": grupo.partido_id.values, "momento": momentos})
        trozos.append(cruce.merge(horas, on="momento", how="left").drop(columns="momento"))
        time.sleep(0.3)  # ser amables con la API gratuita

    if not trozos:
        return clima_vacio(partidos)
    clima = partidos[["partido_id"]].merge(pd.concat(trozos), on="partido_id", how="left")
    log.info("Clima encontrado para %d de %d partidos", clima.temperatura.notna().sum(), len(clima))
    return clima


def pronostico_partido(local: str, fecha, hora: str) -> dict | None:
    """Pronóstico del clima en el estadio del local a la hora del partido, o None si no hay."""
    if local not in config.ESTADIOS:
        return None
    try:
        horas = consultar_open_meteo(*config.ESTADIOS[local], fecha, fecha, pronostico=True)
    except Exception as error:
        log.warning("Sin pronóstico del clima: %s", error)
        return None
    fila = horas[horas.momento == momento_partido(fecha, hora)]
    return None if fila.empty else fila.iloc[0][COLUMNAS_CLIMA].to_dict()
