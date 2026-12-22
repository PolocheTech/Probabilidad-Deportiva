"""Pruebas automáticas (corren con `pytest`). Usan datos inventados, sin internet."""
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from fred.datos import limpiar
from fred.probabilidades import matriz_marcadores, resumen_mercados
from fred.rasgos import construir_rasgos


def partidos_de_prueba() -> pd.DataFrame:
    """Tres equipos que juegan entre sí con resultados conocidos."""
    crudo = pd.DataFrame({
        "Div": "E0",
        "Date": ["01/08/2026", "08/08/2026", "15/08/2026", "22/08/2026"],
        "Time": "15:00",
        "HomeTeam": ["A", "B", "A", "C"],
        "AwayTeam": ["B", "C", "C", "A"],
        "FTHG": [2, 1, 3, 0], "FTAG": [0, 1, 1, 4],
        "FTR": ["H", "D", "H", "A"],
        "HS": 10, "AS": 8, "HST": 4, "AST": 3, "HC": 5, "AC": 4, "HR": 0, "AR": 0,
    })
    return limpiar(crudo)


def rasgos_de_prueba():
    partidos = partidos_de_prueba()
    clima = partidos[["partido_id"]].assign(temperatura=np.nan, lluvia_mm=np.nan, viento_kmh=np.nan)
    valores = pd.DataFrame({"equipo": ["A", "B", "C"], "valor_millones": np.nan})
    eventos = pd.DataFrame(columns=["fecha", "equipo", "bajas_clave", "cambio_tactico"])
    eventos["fecha"] = pd.to_datetime(eventos["fecha"])
    return construir_rasgos(partidos, clima, valores, eventos)


def test_sin_fuga_de_datos():
    """El primer partido de cada equipo no puede tener rasgos: no hay pasado."""
    r = rasgos_de_prueba()
    primeros = r[r.partidos_previos == 0]
    assert primeros.gf_forma.isna().all()


def test_promedio_usa_solo_partidos_anteriores():
    """En su 3er partido (vs C el 22/08), A lleva 2 y 3 goles → promedio 2.5."""
    r = rasgos_de_prueba()
    fila = r[(r.equipo == "A") & (r.fecha == "2026-08-22")].iloc[0]
    assert fila.gf_forma == pytest.approx(2.5)
    assert fila.gc_forma == pytest.approx(0.5)


def test_rasgos_del_rival_en_la_misma_fila():
    r = rasgos_de_prueba()
    fila = r[(r.equipo == "C") & (r.fecha == "2026-08-22")].iloc[0]
    assert fila.rival == "A"
    assert fila.gf_forma_rival == pytest.approx(2.5)


def test_matriz_suma_uno_y_mercados_coherentes():
    m = matriz_marcadores(1.6, 1.1)
    assert m.sum() == pytest.approx(1.0)
    r = resumen_mercados(m)
    assert r["p_local"] + r["p_empate"] + r["p_visitante"] == pytest.approx(1.0)
    assert r["p_local"] > r["p_visitante"]        # más goles esperados → más probable ganar
    assert 0 < r["p_mas_25"] < 1


CARPETA_SALIDAS = Path(__file__).resolve().parent.parent / "salidas"

@pytest.mark.skipif(not (CARPETA_SALIDAS / "modelo.joblib").exists(),
                    reason="Primero corre actualizar.py para generar salidas/")
def test_tabla_enfrentamientos():
    from fred.prediccion import cargar_contexto, tabla_enfrentamientos

    t = tabla_enfrentamientos(cargar_contexto(CARPETA_SALIDAS))
    equipos = set(t.local)

    # 1) Columnas exactas
    assert list(t.columns) == ["local", "visitante", "lambda_local", "lambda_visitante"]

    # 2) n equipos → n × (n - 1) parejas
    assert len(t) == len(equipos) * (len(equipos) - 1)

    # 3) Ningún equipo juega contra sí mismo
    assert (t.local != t.visitante).all()

    # 4) No hay parejas repetidas (pista: t.duplicated(subset=[...]).any())
    assert not t.duplicated(subset=["local", "visitante"]).any()

    # 5) Todos los lambdas son mayores que 0
    assert (t.lambda_local > 0).all()
    assert (t.lambda_visitante > 0).all()
    
    # 6) Burnley no está en `equipos` (descendió)
    assert "Burnley" not in equipos