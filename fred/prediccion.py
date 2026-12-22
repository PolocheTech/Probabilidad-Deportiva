"""Predicción de partidos futuros.

Truco para no repetir código: el partido futuro se agrega como una fila SIN goles y se
vuelve a llamar a construir_rasgos. Como todo usa shift(1), esa fila recibe los rasgos
calculados con todos los partidos anteriores, igual que en el entrenamiento.

Las funciones DEVUELVEN datos (diccionarios y tablas); imprimir o graficar es trabajo
de quien las llama (cuaderno, actualizar.py o app.py).
"""
import logging
from dataclasses import dataclass
from pathlib import Path
from itertools import permutations

import numpy as np
import pandas as pd

from . import config
from . import clima as modulo_clima
from .datos import lista_equipos
from .modelo import ModeloFred, cargar_modelo, guardar_modelo
from .probabilidades import matriz_marcadores, resumen_mercados
from .rasgos import construir_rasgos

log = logging.getLogger(__name__)



@dataclass
class Contexto:
    """Todo lo necesario para predecir: historia, clima, datos manuales y el modelo."""
    partidos: pd.DataFrame
    clima: pd.DataFrame
    valores: pd.DataFrame
    eventos: pd.DataFrame
    modelo: ModeloFred

    @property
    def equipos(self) -> list[str]:
        return lista_equipos(self.partidos)


ARCHIVOS = {"partidos": "partidos.csv", "clima": "clima.csv",
            "valores": "valor_equipos.csv", "eventos": "eventos_partidos.csv"}

def guardar_contexto(contexto: Contexto, carpeta: Path | str) -> None:
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    for atributo, archivo in ARCHIVOS.items():
        getattr(contexto, atributo).to_csv(carpeta / archivo, index=False)
    guardar_modelo(contexto.modelo, carpeta / "modelo.joblib")

def cargar_contexto(carpeta: Path | str) -> Contexto:
    carpeta = Path(carpeta)
    partidos = pd.read_csv(carpeta / ARCHIVOS["partidos"], parse_dates=["fecha"], dtype={"hora": str})
    eventos = pd.read_csv(carpeta / ARCHIVOS["eventos"], parse_dates=["fecha"])
    return Contexto(partidos=partidos, clima=pd.read_csv(carpeta / ARCHIVOS["clima"]),
                    valores=pd.read_csv(carpeta / ARCHIVOS["valores"]), eventos=eventos,
                    modelo=cargar_modelo(carpeta / "modelo.joblib"))

def predecir(contexto: Contexto, local: str, visitante: str, fecha=None, hora: str = "15:00",
            bajas_local: int = 0, bajas_visitante: int = 0,
            cambio_tactico_local: int = 0, cambio_tactico_visitante: int = 0,
            clima="auto", escenario_expulsion: str | None = None) -> dict:
    """Predice un partido.

    clima: "auto" (pronóstico de Open-Meteo), un dict {"temperatura", "lluvia_mm", "viento_kmh"} o None.
    escenario_expulsion: None, "local" o "visitante".
    Devuelve un diccionario con goles esperados, probabilidades, marcadores, matriz y avisos.
    """
    for equipo in (local, visitante):
        if equipo not in contexto.equipos:
            raise ValueError(f"'{equipo}' no está en los datos. Disponibles: {', '.join(contexto.equipos)}")
    if local == visitante:
        raise ValueError("El local y el visitante deben ser distintos")

    fecha = pd.Timestamp(fecha).normalize() if fecha is not None else pd.Timestamp.today().normalize()
    partidos, modelo = contexto.partidos, contexto.modelo
    avisos = []

    # 1) El partido futuro como una fila más, sin goles
    nuevo_id = int(partidos.partido_id.max()) + 1
    fila = {c: np.nan for c in partidos.columns}
    fila.update(partido_id=nuevo_id, liga=partidos.liga.iloc[-1], fecha=fecha, hora=str(hora),
                local=local, visitante=visitante)
    extendido = pd.concat([partidos, pd.DataFrame([fila])], ignore_index=True)

    # 2) Clima del partido
    clima_partido = {c: np.nan for c in modulo_clima.COLUMNAS_CLIMA}
    if isinstance(clima, dict):
        clima_partido.update(clima)
    elif clima == "auto":
        pronostico = modulo_clima.pronostico_partido(local, fecha, hora)
        if pronostico:
            clima_partido.update(pronostico)
        else:
            avisos.append("No se pudo obtener el pronóstico del clima (sin conexión o fecha a más de 16 días).")
    clima_ext = pd.concat([contexto.clima, pd.DataFrame([{"partido_id": nuevo_id, **clima_partido}])],
                            ignore_index=True)

    # 3) Bajas y cambios tácticos del partido
    eventos_ext = pd.concat([contexto.eventos, pd.DataFrame([
        {"fecha": fecha, "equipo": local, "bajas_clave": bajas_local, "cambio_tactico": cambio_tactico_local},
        {"fecha": fecha, "equipo": visitante, "bajas_clave": bajas_visitante, "cambio_tactico": cambio_tactico_visitante},
    ])], ignore_index=True).drop_duplicates(subset=["fecha", "equipo"], keep="last")

    ignorados = [nombre for nombre, dado, rasgo in [
        ("bajas", bajas_local or bajas_visitante, "bajas_clave"),
        ("cambio táctico", cambio_tactico_local or cambio_tactico_visitante, "cambio_tactico"),
        ("clima", not np.isnan(clima_partido["temperatura"]), "temperatura"),
    ] if dado and rasgo not in modelo.rasgos]
    if ignorados:
        avisos.append(f"El modelo no usa: {', '.join(ignorados)} (no hay historia suficiente de esos datos "
                        f"o se eligió el modelo simple), así que no cambian la predicción.")

    # 4) Mismos rasgos que en el entrenamiento → goles esperados
    rasgos = construir_rasgos(extendido, clima_ext, contexto.valores, eventos_ext)
    filas = rasgos[rasgos.partido_id == nuevo_id].sort_values("es_local", ascending=False)  # local primero
    lambda_local, lambda_visitante = (float(x) for x in modelo.goles_esperados(filas))

    if escenario_expulsion == "local":
        lambda_local *= modelo.efecto_roja["favor"]
        lambda_visitante *= modelo.efecto_roja["contra"]
    elif escenario_expulsion == "visitante":
        lambda_visitante *= modelo.efecto_roja["favor"]
        lambda_local *= modelo.efecto_roja["contra"]

    # 5) Probabilidades
    matriz = matriz_marcadores(lambda_local, lambda_visitante)
    return {
        "local": local, "visitante": visitante, "fecha": fecha.strftime("%Y-%m-%d"), "hora": str(hora),
        "lambda_local": lambda_local, "lambda_visitante": lambda_visitante,
        **resumen_mercados(matriz),
        "clima": clima_partido, "bajas_local": bajas_local, "bajas_visitante": bajas_visitante,
        "escenario_expulsion": escenario_expulsion or "",
        "matriz": matriz, "avisos": avisos,
    }

def predecir_proximos(contexto: Contexto, proximos: pd.DataFrame, clima="auto") -> pd.DataFrame:
    """Predice una tabla de partidos (como la de leer_proximos) y devuelve una fila por partido."""
    filas = []
    for p in proximos.itertuples(index=False):
        try:
            r = contexto.predecir(contexto, p.local, p.visitante, fecha=p.fecha, hora=p.hora, clima=clima)
        except ValueError as error:
            log.warning("Se omite %s vs %s: %s", p.local, p.visitante, error)
            continue
        i, j, _ = r["marcadores"][0]
        fila = {"fecha": r["fecha"], "hora": r["hora"], "local": r["local"], "visitante": r["visitante"],
                "lambda_local": round(r["lambda_local"], 3), "lambda_visitante": round(r["lambda_visitante"], 3),
                "p_local": round(r["p_local"], 4), "p_empate": round(r["p_empate"], 4),
                "p_visitante": round(r["p_visitante"], 4), "p_mas_25": round(r["p_mas_25"], 4),
                "p_ambos_marcan": round(r["p_ambos_marcan"], 4), "marcador_probable": f"{i}-{j}"}
        cuotas = [getattr(p, c, np.nan) for c in ("cuota_local", "cuota_empate", "cuota_visitante")]
        if not any(pd.isna(cuotas)):   # probabilidad implícita del mercado, para comparar
            implicitas = 1 / np.array(cuotas, dtype=float)
            implicitas /= implicitas.sum()
            fila.update(mercado_local=round(implicitas[0], 4), mercado_empate=round(implicitas[1], 4),
                        mercado_visitante=round(implicitas[2], 4))
        filas.append(fila)
    return pd.DataFrame(filas)

def como_texto(r: dict) -> str:
    """Resumen legible de una predicción (para la terminal o la página)."""
    lineas = [f"{r['local']} vs {r['visitante']} — {r['fecha']} {r['hora']}"]
    if r["escenario_expulsion"]:
        lineas.append(f"Escenario: expulsión del {r['escenario_expulsion']}")
    lineas.append(f"Goles esperados: {r['local']} {r['lambda_local']:.2f} | {r['visitante']} {r['lambda_visitante']:.2f}")
    c = r["clima"]
    if not np.isnan(c["temperatura"]):
        lineas.append(f"Clima: {c['temperatura']:.1f} °C, lluvia {c['lluvia_mm']:.1f} mm, viento {c['viento_kmh']:.0f} km/h")
    lineas += ["",
                f"Gana {r['local']}: {r['p_local']:.1%}",
                f"Empate: {r['p_empate']:.1%}",
                f"Gana {r['visitante']}: {r['p_visitante']:.1%}",
                "",
                f"Más de 2.5 goles: {r['p_mas_25']:.1%}",
                f"Ambos marcan: {r['p_ambos_marcan']:.1%}",
                "",
                "Marcadores más probables: " + ", ".join(f"{i}-{j} ({p:.1%})" for i, j, p in r["marcadores"])]
    lineas += [f"⚠️ {a}" for a in r["avisos"]]
    return "\n".join(lineas)

def tabla_enfrentamientos(contexto: Contexto, fecha=None) -> pd.DataFrame:
    """Goles esperados de TODAS las parejas local-visitante de la temporada actual.

    Devuelve columnas: local, visitante, lambda_local, lambda_visitante.
    """
    limite = contexto.partidos.fecha.max() - pd.Timedelta(days=60)
    mascara = contexto.partidos.fecha >= limite
    recientes = contexto.partidos[mascara]
    equipos = lista_equipos(recientes)
    
    filas = []
    for local, visitante in permutations(equipos, 2):
        resultado = predecir(contexto, local, visitante, fecha=fecha, clima=None)
        filas.append({
            "local": local,
            "visitante": visitante,
            "lambda_local": round(resultado["lambda_local"], 4),
            "lambda_visitante":round(resultado["lambda_visitante"], 4),
        })
    return pd.DataFrame(filas)


def info_modelo(contexto: Contexto) -> dict:
        # Datos del modelo que necesita la página: tipo, fecha, efecto de expulsión y tamaño de la matriz.
    modelo = contexto.modelo

    return {
        "tipo": modelo.tipo,
        "entrenado_hasta": modelo.entrenado_hasta,
        "efecto_roja": {clave: float(valor) for clave, valor in modelo.efecto_roja.items()},
        "max_goles": config.MAX_GOLES,
    }