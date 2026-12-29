# ⚽ Algoritmo Fred

Probabilidades de partidos de fútbol (Premier League) con **regresión de Poisson**.

Cada viernes el proyecto se actualiza solo: descarga los partidos, vuelve a entrenar el modelo,
calcula las probabilidades de los partidos que vienen y publica los resultados en Hugging Face,
donde una página web los muestra.

**Qué calcula** para cada partido:

- Probabilidad de que gane el local, empate o gane el visitante (1X2).
- Más o menos de 2,5 goles y si ambos equipos marcan.
- Los marcadores más probables.
- Un escenario opcional de expulsión (tarjeta roja a favor o en contra).

## Cómo funciona (resumen)

1. Para cada equipo se calculan **rasgos** con lo que pasó *antes* de cada partido: forma reciente
   (últimos 5 partidos), goles a favor y en contra, tiros, clima, etc. Se usa `shift(1)` para que
   el modelo nunca vea el resultado del partido que intenta predecir (sin fuga de datos).
2. Una **regresión de Poisson** estima cuántos goles se esperan de cada equipo (λ local y λ visitante).
3. Con esos dos números se arma una **matriz de marcadores** (0 a 9 goles por equipo) y de ahí salen
   todas las probabilidades.
4. El modelo se evalúa con **validación cruzada temporal** (siempre entrena con el pasado y prueba
   con el futuro) y se elige entre una versión *completa* y una *simple* según la desviación de Poisson.

## Estructura

```
Probabilidad-Deportiva/
├── fred/                     # el paquete (la lógica, sin prints ni gráficos)
│   ├── config.py             # TODO lo configurable: temporadas, rutas, estadios, rasgos
│   ├── datos.py              # carga y limpieza de partidos, próximos partidos y datos manuales
│   ├── clima.py              # clima histórico y pronóstico (Open-Meteo)
│   ├── rasgos.py             # rasgos de cada equipo ANTES de cada partido (shift(1))
│   ├── probabilidades.py     # de (λ local, λ visitante) a 1X2, más/menos 2.5, marcadores…
│   ├── modelo.py             # entrenar, evaluar, guardar y cargar el modelo
│   ├── prediccion.py         # predecir un partido o una lista de partidos
│   ├── graficos.py           # mapa de calor de marcadores y pesos del modelo
│   └── publicar.py           # subir resultados a Hugging Face
├── actualizar.py             # el proceso completo (lo corre GitHub Actions cada viernes)
├── app.py                    # versión completa con Gradio, para usar en tu computador
├── espacio/                  # la página web publicada (HTML + CSS + JavaScript, sin servidor)
│   ├── index.html            # estructura de la página
│   ├── estilos.css           # aspecto
│   └── app.js                # lee los CSV de Hugging Face y calcula las probabilidades
├── datos/manuales/           # valor_equipos.csv y eventos_partidos.csv (los llenas tú)
├── tests/test_fred.py        # pruebas automáticas (pytest)
└── .github/workflows/        # actualizar.yml (cada viernes) y sincronizar_space.yml
```

Orden de dependencias: `config → datos → clima → rasgos → probabilidades → modelo → prediccion`.
Cada módulo solo usa a los que están antes que él.

## Flujo de los datos

```
football-data.co.uk ─┐
Open-Meteo (clima) ──┼─► actualizar.py ─► salidas/ ─► Hugging Face (conjunto de datos)
datos/manuales/ ─────┘                                        │
                                                              ▼
                                              espacio/app.js (la página web)
```

Archivos que genera `actualizar.py` en `salidas/` (esta carpeta no se sube a Git):

| Archivo | Para qué sirve |
|---|---|
| `modelo.joblib`, `partidos.csv`, `clima.csv`, … | el modelo entrenado y los datos con que se entrenó |
| `dataset_equipos.csv`, `dataset_partidos.csv` | tablas de rasgos, para revisar o analizar |
| `evaluacion.csv` | comparación entre el modelo completo y el simple |
| `enfrentamientos.csv` | λ de todas las parejas posibles de equipos (la página los usa para el predictor libre) |
| `info_modelo.json` | tipo de modelo, fecha de entrenamiento y efecto de la expulsión |
| `predicciones.csv` | probabilidades de los próximos partidos |
| `historial/predicciones_AAAA-MM-DD.csv` | copia de cada semana, para comparar con los resultados reales |

## Usarlo en tu computador

```bash
python -m venv .venv
source .venv/bin/activate          # fish: source .venv/bin/activate.fish
pip install -r requirements.txt

pytest                              # pruebas
python actualizar.py --sin-clima    # proceso completo (los resultados quedan en salidas/)
python app.py                       # abre la página de Gradio en http://127.0.0.1:7860
```

Opciones de `actualizar.py`: `--fuentes E0.csv` (CSV locales), `--proximos fixtures.csv`,
`--salida carpeta`, `--sin-clima`, `--modelo completo|simple|auto`, `--subir usuario/fred-datos`.

Desde un cuaderno o la consola de Python:

```python
from fred.prediccion import cargar_contexto, predecir, como_texto
ctx = cargar_contexto("salidas")
r = predecir(ctx, "Arsenal", "Chelsea", fecha="2026-12-19", hora="17:30", bajas_local=2)
print(como_texto(r))
```

### Probar la página web en tu computador

Después de correr `actualizar.py`, copia `enfrentamientos.csv`, `info_modelo.json` y
`predicciones.csv` de `salidas/` a la carpeta `espacio/` y sírvela:

```bash
python -m http.server 8000          # luego abre http://localhost:8000/espacio/
```

En `espacio/app.js`, `BASE` es la dirección de donde se leen los datos. Para pruebas locales
déjala vacía (`""`); para publicar, apunta al conjunto de datos de Hugging Face.

## Datos manuales

Los archivos de `datos/manuales/` ya vienen en el repositorio (con las columnas y los equipos, pero
sin valores). Si los borras, `actualizar.py` los vuelve a crear. Llénalos en Excel o Google Sheets
y sube los cambios a Git:

- `valor_equipos.csv` → `valor_millones` de cada plantilla (por ejemplo, de Transfermarkt).
- `eventos_partidos.csv` → por equipo y fecha: `bajas_clave` (titulares que no jugaron) y
  `cambio_tactico` (1 si cambió de entrenador o de sistema).

Mientras estén vacíos, el modelo no los usa. Los rasgos con datos en menos del 25 % de las filas
también se descartan (`COBERTURA_MINIMA` en `config.py`); por eso los xG solo cuentan cuando hay
suficientes partidos con ese dato.

## Automatización (una sola vez)

1. **Hugging Face**
   - Crea un token en *Settings → Access Tokens* con permiso de **escritura**.
   - Crea un Space: *New Space → SDK **Static** (gratis)*. La página es solo HTML, CSS y JavaScript,
     así que no necesita servidor.
   - El conjunto de datos (*dataset*) se crea solo la primera vez que corre `actualizar.py`.
2. **GitHub** (*Settings → Secrets and variables → Actions*)
   - Secreto `HF_TOKEN` = el token de Hugging Face. **Nunca lo pegues en el código ni en un chat.**
   - Variable `HF_REPO_DATOS` = `tu_usuario/fred-datos`.
   - Variable `HF_SPACE` = `tu_usuario/nombre-del-space`.
3. En la pestaña *Actions*, corre **Actualizar predicciones** con *Run workflow* (la primera vez
   a mano) y luego **Sincronizar Space**. Desde ahí:
   - **Actualizar predicciones** corre cada viernes a las 22:00 (hora de Colombia): primero las
     pruebas, luego el proceso completo y la subida a Hugging Face.
   - **Sincronizar Space** sube la página cuando cambian los archivos de `espacio/` en `main`.

## Cambiar de temporada o de liga

Todo en `fred/config.py`: `TEMPORADAS`, `LIGA` (por ejemplo `SP1` para LaLiga) y `ESTADIOS`
(coordenadas de los equipos nuevos, con el nombre exacto del CSV).

## Límites del modelo

- Es un modelo estadístico sencillo: no conoce alineaciones, lesiones de última hora, el árbitro
  ni el estado anímico del equipo. Solo ve lo que hay en los datos.
- Las probabilidades no son certezas: un 55 % significa que, repitiendo el partido muchas veces,
  se espera esa proporción, no que el resultado esté garantizado.
- Para saber si el modelo sirve, compara cada semana `historial/predicciones_*.csv` con los
  resultados reales.

## Ideas para mejorar

- Árbitro y distancia de viaje como rasgos nuevos.
- Llenar `valor_equipos.csv` y `eventos_partidos.csv` con regularidad.
- Medir el acierto de las predicciones guardadas en `historial/`.
