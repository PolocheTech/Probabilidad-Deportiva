from fred.prediccion import Contexto, guardar_contexto, predecir_proximos, tabla_enfrentamientos, info_modelo
import csv

log.info("Calculando todos los enfrentamientos")
# a) llama a tabla_enfrentamientos(contexto) y guárdala con .to_csv(...) en salida / "enfrentamientos.csv"
#    (acuérdate de index=False, como en los otros to_csv del archivo)
# b) abre salida / "info_modelo.json" en modo escritura y guarda info_modelo(contexto) con json.dump

def actualizar():
    filas = [
        ["equipo_local", "equipo_visitante", "resultado"]
    ]

    with open("enfrentamiento.csv", mode="w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerows(filas)

