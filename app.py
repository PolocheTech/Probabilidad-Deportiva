"""Página de Fred en Hugging Face Spaces (Gradio).

Al arrancar descarga del conjunto de datos de Hugging Face (variable HF_REPO_DATOS) lo que
generó actualizar.py: partidos, clima, datos manuales, el modelo y las predicciones.
Para probarla en tu computador: primero `python actualizar.py` y luego `python app.py`.
"""
import os
from pathlib import Path

import gradio as gr
import pandas as pd

from fred import config
from fred.graficos import grafico_matriz
from fred.prediccion import cargar_contexto, como_texto, predecir

REPO_DATOS = os.environ.get("HF_REPO_DATOS", "")   # por ejemplo "PolocheTech/fred-datos"


def carpeta_de_datos() -> Path:
    if REPO_DATOS:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(REPO_DATOS, repo_type="dataset"))
    return config.CARPETA_SALIDAS


CARPETA = carpeta_de_datos()
CONTEXTO = cargar_contexto(CARPETA)
RUTA_PREDICCIONES = CARPETA / "predicciones.csv"
PREDICCIONES = pd.read_csv(RUTA_PREDICCIONES) if RUTA_PREDICCIONES.exists() else pd.DataFrame()
EQUIPOS = CONTEXTO.equipos


def tabla_fin_de_semana() -> pd.DataFrame:
    if PREDICCIONES.empty:
        return pd.DataFrame({"aviso": ["Todavía no hay predicciones de próximos partidos"]})
    tabla = PREDICCIONES[["fecha", "hora", "local", "visitante", "p_local", "p_empate",
                          "p_visitante", "p_mas_25", "p_ambos_marcan", "marcador_probable"]].copy()
    for col in ["p_local", "p_empate", "p_visitante", "p_mas_25", "p_ambos_marcan"]:
        tabla[col] = (tabla[col] * 100).round(1).astype(str) + " %"
    return tabla.rename(columns={"p_local": "Local", "p_empate": "Empate", "p_visitante": "Visitante",
                                 "p_mas_25": "Más de 2.5", "p_ambos_marcan": "Ambos marcan",
                                 "marcador_probable": "Marcador"})


def responder(local, visitante, fecha, hora, bajas_local, bajas_visitante,
              tactico_local, tactico_visitante, modo_clima, temperatura, lluvia, viento, expulsion):
    if modo_clima == "Pronóstico automático":
        clima = "auto"
    elif modo_clima == "Manual":
        clima = {"temperatura": temperatura, "lluvia_mm": lluvia, "viento_kmh": viento}
    else:
        clima = None
    escenario = {"Ninguna": None, "Local": "local", "Visitante": "visitante"}[expulsion]
    try:
        r = predecir(CONTEXTO, local, visitante, fecha=fecha or None, hora=hora or "15:00",
                     bajas_local=int(bajas_local), bajas_visitante=int(bajas_visitante),
                     cambio_tactico_local=int(tactico_local), cambio_tactico_visitante=int(tactico_visitante),
                     clima=clima, escenario_expulsion=escenario)
    except ValueError as error:
        return f"⚠️ {error}", None
    texto = como_texto(r).replace("\n", "  \n")   # saltos de línea en Markdown
    return texto, grafico_matriz(r)


with gr.Blocks(title="Algoritmo Fred") as pagina:
    gr.Markdown(f"# ⚽ Algoritmo Fred\nProbabilidades de partidos de la Premier League con regresión de Poisson. "
                f"Modelo **{CONTEXTO.modelo.tipo}**, entrenado con partidos hasta "
                f"**{CONTEXTO.modelo.entrenado_hasta}**.")

    with gr.Tab("Próximos partidos"):
        gr.Dataframe(tabla_fin_de_semana(), interactive=False)

    with gr.Tab("Predecir un partido"):
        with gr.Row():
            local = gr.Dropdown(EQUIPOS, label="Local", value=EQUIPOS[0])
            visitante = gr.Dropdown(EQUIPOS, label="Visitante", value=EQUIPOS[1])
            fecha = gr.Textbox(label="Fecha (AAAA-MM-DD)", placeholder="vacío = hoy")
            hora = gr.Textbox(label="Hora (hora de Londres)", value="15:00")
        with gr.Row():
            bajas_local = gr.Slider(0, 6, step=1, value=0, label="Bajas clave del local")
            bajas_visitante = gr.Slider(0, 6, step=1, value=0, label="Bajas clave del visitante")
            tactico_local = gr.Checkbox(label="Cambio táctico del local")
            tactico_visitante = gr.Checkbox(label="Cambio táctico del visitante")
        with gr.Row():
            modo_clima = gr.Radio(["Pronóstico automático", "Manual", "Sin clima"],
                                  value="Pronóstico automático", label="Clima")
            temperatura = gr.Number(value=10, label="Temperatura (°C)")
            lluvia = gr.Number(value=0, label="Lluvia (mm)")
            viento = gr.Number(value=15, label="Viento (km/h)")
        expulsion = gr.Radio(["Ninguna", "Local", "Visitante"], value="Ninguna",
                             label="Escenario: ¿quién se queda con 10?")
        boton = gr.Button("Calcular probabilidades", variant="primary")
        with gr.Row():
            resultado = gr.Markdown()
            grafico = gr.Plot()
        boton.click(responder,
                    inputs=[local, visitante, fecha, hora, bajas_local, bajas_visitante, tactico_local,
                            tactico_visitante, modo_clima, temperatura, lluvia, viento, expulsion],
                    outputs=[resultado, grafico])

    with gr.Tab("¿Qué tan bueno es?"):
        ruta = CARPETA / "evaluacion.csv"
        if ruta.exists():
            gr.Markdown("Métricas en partidos que el modelo no vio al entrenar (**más bajo = mejor**, "
                        "salvo el acierto).")
            gr.Dataframe(pd.read_csv(ruta).rename(columns={"Unnamed: 0": "modelo"}).round(4), interactive=False)
        gr.Markdown("Peso de cada rasgo (1 = no influye; >1 aumenta los goles esperados):")
        gr.Dataframe(CONTEXTO.modelo.pesos().round(3).reset_index().rename(
            columns={"index": "rasgo", 0: "multiplicador"}), interactive=False)

if __name__ == "__main__":
    pagina.launch()
