# ⚽ Algoritmo Fred

Probabilidades de partidos de fútbol (Premier League) con **regresión de Poisson**.
Cada viernes se actualiza solo: descarga los partidos, vuelve a entrenar el modelo, predice los
partidos del fin de semana y publica los resultados en Hugging Face.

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
├── app.py                    # la página de Gradio (Hugging Face Spaces)
├── datos/manuales/           # valor_equipos.csv y eventos_partidos.csv (los llenas tú)
├── tests/test_fred.py        # pruebas automáticas (pytest)
└── .github/workflows/        # actualizar.yml (cada viernes) y sincronizar_space.yml
```

Orden de dependencias: `config → datos → clima → rasgos → probabilidades → modelo → prediccion`.
Cada módulo solo usa a los que están antes que él.

## Usarlo en tu computador

```bash
python -m venv .venv
source .venv/bin/activate          # fish: source .venv/bin/activate.fish
pip install -r requirements.txt

pytest                              # pruebas
python actualizar.py --sin-clima    # proceso completo (los resultados quedan en salidas/)
python app.py                       # abre la página en http://127.0.0.1:7860
```

Opciones de `actualizar.py`: `--fuentes E0.csv` (CSV locales), `--sin-clima`,
`--modelo completo|simple|auto`, `--subir usuario/fred-datos`.

Desde un cuaderno o la consola de Python:

```python
from fred.prediccion import cargar_contexto, predecir, como_texto
ctx = cargar_contexto("salidas")
r = predecir(ctx, "Arsenal", "Chelsea", fecha="2026-12-19", hora="17:30", bajas_local=2)
print(como_texto(r))
```

## Datos manuales

`datos/manuales/` se crea solo la primera vez. Llénalo en Excel o Google Sheets:

- `valor_equipos.csv` → `valor_millones` de cada plantilla (por ejemplo, de Transfermarkt).
- `eventos_partidos.csv` → por equipo y fecha: `bajas_clave` (titulares que no jugaron) y
  `cambio_tactico` (1 si cambió de entrenador o de sistema).

Mientras estén vacíos, el modelo no los usa. Los rasgos con datos en menos del 25 % de las filas
también se descartan (`COBERTURA_MINIMA` en `config.py`).

## Automatización (una sola vez)

1. **Hugging Face**
   - Crea un token en *Settings → Access Tokens* con permiso de **escritura**.
   - Crea un Space: *New Space → SDK Gradio → hardware CPU basic (gratis)*.
     En *Settings → Variables* del Space agrega `HF_REPO_DATOS = tu_usuario/fred-datos`.
2. **GitHub** (*Settings → Secrets and variables → Actions*)
   - Secreto `HF_TOKEN` = el token de Hugging Face.
   - Variable `HF_REPO_DATOS` = `tu_usuario/fred-datos` (el conjunto de datos se crea solo).
   - Variable `HF_SPACE` = `tu_usuario/nombre-del-space`.
3. En la pestaña *Actions*, corre **Actualizar predicciones** con *Run workflow* (la primera vez
   a mano) y luego **Sincronizar Space**. Desde ahí, se actualiza solo cada viernes a las 22:00
   (hora de Colombia).

## Cambiar de temporada o de liga

Todo en `fred/config.py`: `TEMPORADAS`, `LIGA` (por ejemplo `SP1` para LaLiga) y `ESTADIOS`
(coordenadas de los equipos nuevos, con el nombre exacto del CSV).
