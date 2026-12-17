"""Configuración central del algoritmo Fred.

Todo lo que cambia con la temporada o la liga se toca AQUÍ y en ningún otro archivo.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Fuentes de datos (football-data.co.uk)
# ---------------------------------------------------------------------------
LIGA = "E0"                      # E0 = Premier League
TEMPORADAS = ["2526", "2627"]    # "2526" = 2025/26. Agrega o quita temporadas aquí.
FUENTES = [f"https://www.football-data.co.uk/mmz4281/{t}/{LIGA}.csv" for t in TEMPORADAS]
URL_PROXIMOS = "https://www.football-data.co.uk/fixtures.csv"

# ---------------------------------------------------------------------------
# Rutas del proyecto
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent.parent
CARPETA_MANUALES = RAIZ / "datos" / "manuales"   # valor_equipos.csv y eventos_partidos.csv
CARPETA_SALIDAS = RAIZ / "salidas"               # todo lo que genera actualizar.py

# ---------------------------------------------------------------------------
# Parámetros del modelo
# ---------------------------------------------------------------------------
PARTIDOS_FORMA = 5               # Ventana de "forma reciente"
MINIMO_PARTIDOS_PREVIOS = 3      # Para entrenar, cada equipo debe llevar al menos estos partidos
PROPORCION_ENTRENAMIENTO = 0.75  # En la evaluación: el 75 % más antiguo entrena, el 25 % evalúa
MAX_GOLES = 10                   # Tamaño de la matriz de marcadores (0..9 goles)
ALPHAS = (0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)  # Regularizaciones que prueba la validación cruzada
COBERTURA_MINIMA = 0.25          # Un rasgo se usa solo si tiene datos en al menos el 25 % de las filas

# ---------------------------------------------------------------------------
# Clima (Open-Meteo, gratis y sin clave)
# ---------------------------------------------------------------------------
ZONA_HORARIA = "Europe/London"   # Zona horaria de las horas del CSV
VARIABLES_CLIMA = {"temperature_2m": "temperatura", "precipitation": "lluvia_mm", "wind_speed_10m": "viento_kmh"}

# Coordenadas (latitud, longitud) de cada estadio. Los nombres deben ser IGUALES a los del CSV.
ESTADIOS = {
    "Arsenal": (51.5549, -0.1084), "Aston Villa": (52.5092, -1.8848),
    "Bournemouth": (50.7352, -1.8383), "Brentford": (51.4907, -0.2886),
    "Brighton": (50.8616, -0.0837), "Burnley": (53.7890, -2.2302),
    "Chelsea": (51.4817, -0.1910), "Coventry": (52.4481, -1.4955),
    "Crystal Palace": (51.3983, -0.0855), "Everton": (53.4246, -3.0026),
    "Fulham": (51.4749, -0.2217), "Hull": (53.7462, -0.3678),
    "Ipswich": (52.0550, 1.1447), "Leeds": (53.7778, -1.5722),
    "Liverpool": (53.4308, -2.9608), "Man City": (53.4831, -2.2004),
    "Man United": (53.4631, -2.2913), "Newcastle": (54.9756, -1.6217),
    "Nott'm Forest": (52.9400, -1.1328), "Sunderland": (54.9146, -1.3884),
    "Tottenham": (51.6043, -0.0664), "West Ham": (51.5386, -0.0166),
    "Wolves": (52.5902, -2.1304),
}

# ---------------------------------------------------------------------------
# Columnas de football-data.co.uk → nombres en español
# ---------------------------------------------------------------------------
COLUMNAS = {
    "Div": "liga", "Date": "fecha", "Time": "hora",
    "HomeTeam": "local", "AwayTeam": "visitante",
    "FTHG": "goles_local", "FTAG": "goles_visitante", "FTR": "resultado",
    "HxG": "xg_local", "AxG": "xg_visitante",            # goles esperados (desde 2026/27)
    "HS": "tiros_local", "AS": "tiros_visitante",
    "HST": "tiros_puerta_local", "AST": "tiros_puerta_visitante",
    "HC": "esquinas_local", "AC": "esquinas_visitante",
    "HR": "rojas_local", "AR": "rojas_visitante",
    "B365H": "cuota_local", "B365D": "cuota_empate", "B365A": "cuota_visitante",
}

# ---------------------------------------------------------------------------
# Rasgos que puede usar el modelo
# ---------------------------------------------------------------------------
RASGOS_MODELO = [
    "es_local",
    "gf_forma", "gf_temporada", "tiros_puerta_forma", "dominio_forma", "xg_forma",    # ataque propio
    "gc_forma_rival", "gc_temporada_rival", "tiros_puerta_contra_forma_rival",         # defensa del rival
    "dominio_forma_rival", "xg_contra_forma_rival",
    "rojas_forma", "rojas_forma_rival",                                               # expulsiones
    "dias_descanso", "dias_descanso_rival", "partidos_14d", "partidos_14d_rival",      # fatiga
    "ratio_valor", "bajas_clave", "bajas_clave_rival",                                # plantilla y bajas
    "cambio_tactico", "cambio_tactico_rival",                                         # táctica
    "temperatura", "lluvia_mm", "viento_kmh",                                         # clima
]
# Modelo "simple": solo lo esencial (ventaja de local, ataque propio, defensa rival)
RASGOS_SIMPLES = ["es_local", "gf_temporada", "tiros_puerta_forma",
                    "gc_temporada_rival", "tiros_puerta_contra_forma_rival"]
