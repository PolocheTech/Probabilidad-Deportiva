"""Proceso completo de Fred, de principio a fin. Es lo que corre GitHub Actions cada viernes.

Uso:
    python actualizar.py                      # todo, con datos de internet
    python actualizar.py --sin-clima          # más rápido, sin Open-Meteo
    python actualizar.py --fuentes E0.csv     # usar CSV locales en vez de las URL de config
    python actualizar.py --subir usuario/fred-datos   # además, subir a Hugging Face
"""
import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from fred import config
from fred.clima import clima_de_partidos
from fred.datos import cargar_manuales, cargar_partidos, leer_proximos
from fred.modelo import comparar_modelos, entrenar_modelo_final
from fred.prediccion import (Contexto, guardar_contexto, info_modelo,
                             predecir_proximos, tabla_enfrentamientos)
from fred.rasgos import construir_rasgos, tabla_por_partido

log = logging.getLogger("fred")


def leer_argumentos():
    parser = argparse.ArgumentParser(description="Actualiza datos, modelo y predicciones de Fred")
    parser.add_argument("--fuentes", nargs="+", help="CSV de partidos (por defecto los de config.py)")
    parser.add_argument("--proximos", default=config.URL_PROXIMOS, help="CSV de próximos partidos")
    parser.add_argument("--salida", default=str(config.CARPETA_SALIDAS), help="Carpeta de resultados")
    parser.add_argument("--sin-clima", action="store_true", help="No descargar el clima")
    parser.add_argument("--modelo", choices=["auto", "completo", "simple"], default="auto")
    parser.add_argument("--subir", metavar="USUARIO/REPO", help="Subir resultados a este conjunto de datos de Hugging Face")
    return parser.parse_args()


def main():
    args = leer_argumentos()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    log.info("1/7 Cargando partidos")
    partidos = cargar_partidos(args.fuentes)

    log.info("2/7 Clima y datos manuales")
    clima = clima_de_partidos(partidos, descargar=not args.sin_clima)
    valores, eventos = cargar_manuales(partidos)

    log.info("3/7 Construyendo rasgos")
    datos_equipo = construir_rasgos(partidos, clima, valores, eventos)
    datos_equipo.to_csv(salida / "dataset_equipos.csv", index=False)
    tabla_por_partido(partidos, clima, datos_equipo).to_csv(salida / "dataset_partidos.csv", index=False)

    log.info("4/7 Evaluando modelos (más bajo = mejor)")
    evaluacion = comparar_modelos(datos_equipo, partidos)
    log.info("\n%s", evaluacion.round(4).to_string())
    evaluacion.to_csv(salida / "evaluacion.csv")

    log.info("5/7 Entrenando el modelo final")
    modelo = entrenar_modelo_final(datos_equipo, tipo=args.modelo)
    contexto = Contexto(partidos, clima, valores, eventos, modelo)
    guardar_contexto(contexto, salida)

    log.info("6/7 Calculando todos los enfrentamientos (para la página)")
    tabla_enfrentamientos(contexto).to_csv(salida / "enfrentamientos.csv", index=False)
    with open(salida / "info_modelo.json", "w") as archivo:
        json.dump(info_modelo(contexto), archivo, indent=2)

    log.info("7/7 Prediciendo los próximos partidos")
    try:
        proximos = leer_proximos(args.proximos)
        proximos = proximos[proximos.fecha >= pd.Timestamp.today().normalize()]
    except Exception as error:
        log.warning("No pude leer los próximos partidos: %s", error)
        proximos = pd.DataFrame()
    if proximos.empty:
        log.info("No hay próximos partidos de la liga %s", config.LIGA)
    else:
        predicciones = predecir_proximos(contexto, proximos, clima=None if args.sin_clima else "auto")
        predicciones.to_csv(salida / "predicciones.csv", index=False)
        # Copia con fecha: en Hugging Face se va acumulando el historial de predicciones
        historial = salida / "historial"
        historial.mkdir(exist_ok=True)
        predicciones.to_csv(historial / f"predicciones_{pd.Timestamp.today():%Y-%m-%d}.csv", index=False)
        log.info("\n%s", predicciones[["fecha", "local", "visitante", "p_local", "p_empate",
                                        "p_visitante", "marcador_probable"]].to_string(index=False))

    if args.subir:
        from fred.publicar import subir_a_hugging_face
        subir_a_hugging_face(salida, args.subir)

    log.info("Listo. Resultados en %s", salida)


if __name__ == "__main__":
    main()