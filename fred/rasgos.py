"""Construcción de rasgos: lo que el modelo sabe de cada equipo ANTES de cada partido.

Idea clave (fuga de datos): todos los promedios usan shift(1), así el partido actual
nunca entra en sus propios rasgos. Gracias a eso, si agregamos un partido futuro SIN
goles, recibe sus rasgos exactamente igual que en el entrenamiento (ver prediccion.py).
"""
import numpy as np
import pandas as pd

from . import config

# Pares (nombre en formato equipo): (columna si juega de local, columna si juega de visitante)
PARES = {
    "equipo": ("local", "visitante"), "rival": ("visitante", "local"),
    "goles_favor": ("goles_local", "goles_visitante"), "goles_contra": ("goles_visitante", "goles_local"),
    "xg": ("xg_local", "xg_visitante"), "xg_rival": ("xg_visitante", "xg_local"),
    "tiros": ("tiros_local", "tiros_visitante"), "tiros_rival": ("tiros_visitante", "tiros_local"),
    "tiros_puerta": ("tiros_puerta_local", "tiros_puerta_visitante"),
    "tiros_puerta_rival": ("tiros_puerta_visitante", "tiros_puerta_local"),
    "esquinas": ("esquinas_local", "esquinas_visitante"), "esquinas_rival": ("esquinas_visitante", "esquinas_local"),
    "rojas": ("rojas_local", "rojas_visitante"), "rojas_rival": ("rojas_visitante", "rojas_local"),
}

# Rasgos propios que también se copian al rival con el sufijo _rival
RASGOS_EQUIPO = ["gf_forma", "gc_forma", "gf_temporada", "gc_temporada", "tiros_puerta_forma",
                "tiros_puerta_contra_forma", "dominio_forma", "xg_forma", "xg_contra_forma",
                "rojas_forma", "dias_descanso", "partidos_14d", "valor_millones",
                "bajas_clave", "cambio_tactico", "partidos_previos"]


def a_formato_equipo(partidos: pd.DataFrame) -> pd.DataFrame:
    """Cada partido → dos filas (una por equipo). Así un solo cálculo sirve para ambos."""
    base = ["partido_id", "liga", "fecha", "hora"]
    local = partidos[base].assign(es_local=1, **{n: partidos[c[0]] for n, c in PARES.items()})
    visita = partidos[base].assign(es_local=0, **{n: partidos[c[1]] for n, c in PARES.items()})
    return pd.concat([local, visita]).sort_values(["equipo", "fecha", "partido_id"]).reset_index(drop=True)


def partidos_en_ventana(fechas: pd.Series, dias: int = 14) -> pd.Series:
    """Cuántos partidos jugó el equipo en los `dias` anteriores a cada fecha (fatiga)."""
    f = fechas.values
    ventana = np.timedelta64(dias, "D")
    return pd.Series([int(((f < x) & (f >= x - ventana)).sum()) for x in f], index=fechas.index)


def construir_rasgos(partidos: pd.DataFrame, clima: pd.DataFrame, valores: pd.DataFrame,
                    eventos: pd.DataFrame, partidos_forma: int = config.PARTIDOS_FORMA) -> pd.DataFrame:
    """Devuelve una fila por equipo y partido con todos los rasgos (propios y del rival)."""
    eq = a_formato_equipo(partidos)

    # Dominio del partido: participación en tiros y tiros de esquina (0..1, 0.5 = parejo)
    participacion_tiros = eq.tiros / (eq.tiros + eq.tiros_rival)
    participacion_esquinas = eq.esquinas / (eq.esquinas + eq.esquinas_rival)
    eq["dominio"] = pd.concat([participacion_tiros, participacion_esquinas], axis=1).mean(axis=1)

    g = eq.groupby("equipo")

    def previo(col, n):        # promedio de los n partidos ANTERIORES
        return g[col].transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())

    def acumulado(col):        # promedio de TODOS los partidos anteriores
        return g[col].transform(lambda s: s.shift(1).expanding().mean())

    eq["partidos_previos"] = g.cumcount()
    eq["gf_forma"] = previo("goles_favor", partidos_forma)
    eq["gc_forma"] = previo("goles_contra", partidos_forma)
    eq["gf_temporada"] = acumulado("goles_favor")
    eq["gc_temporada"] = acumulado("goles_contra")
    eq["tiros_puerta_forma"] = previo("tiros_puerta", partidos_forma)
    eq["tiros_puerta_contra_forma"] = previo("tiros_puerta_rival", partidos_forma)
    eq["dominio_forma"] = previo("dominio", partidos_forma)
    eq["xg_forma"] = previo("xg", partidos_forma)
    eq["xg_contra_forma"] = previo("xg_rival", partidos_forma)
    eq["rojas_forma"] = previo("rojas", 10)
    eq["dias_descanso"] = g["fecha"].diff().dt.days.clip(upper=14).fillna(14)
    eq["partidos_14d"] = g["fecha"].transform(partidos_en_ventana)

    # Datos externos: clima (por partido), valor (por equipo), eventos (por fecha y equipo)
    eq = eq.merge(clima, on="partido_id", how="left")
    eq = eq.merge(valores[["equipo", "valor_millones"]], on="equipo", how="left")
    eq = eq.merge(eventos[["fecha", "equipo", "bajas_clave", "cambio_tactico"]],
                    on=["fecha", "equipo"], how="left")
    eq[["bajas_clave", "cambio_tactico"]] = eq[["bajas_clave", "cambio_tactico"]].fillna(0)

    # Copiar los rasgos del rival a la misma fila (sufijo _rival)
    del_rival = eq[["partido_id", "equipo"] + RASGOS_EQUIPO].rename(
        columns={"equipo": "rival", **{c: c + "_rival" for c in RASGOS_EQUIPO}})
    eq = eq.merge(del_rival, on=["partido_id", "rival"], how="left")
    eq["ratio_valor"] = np.log(eq.valor_millones / eq.valor_millones_rival)

    return (eq.sort_values(["fecha", "partido_id", "es_local"], ascending=[True, True, False])
                .reset_index(drop=True))


def tabla_por_partido(partidos: pd.DataFrame, clima: pd.DataFrame, datos_equipo: pd.DataFrame) -> pd.DataFrame:
    """Una fila por partido con columnas local_* y visitante_* (útil para analizar y graficar)."""
    columnas = [c for c in RASGOS_EQUIPO if c != "partidos_previos"]
    local = datos_equipo[datos_equipo.es_local == 1].set_index("partido_id")[columnas].add_prefix("local_")
    visita = datos_equipo[datos_equipo.es_local == 0].set_index("partido_id")[columnas].add_prefix("visitante_")
    return (partidos.set_index("partido_id").join(clima.set_index("partido_id"))
            .join(local).join(visita).reset_index())
