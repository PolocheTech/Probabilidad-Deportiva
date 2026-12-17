"""Gráficos (separados de la lógica para que el resto no dependa de matplotlib)."""
import matplotlib

matplotlib.use("Agg")  # sin ventana: funciona en servidores, GitHub Actions y Hugging Face
import matplotlib.pyplot as plt


def grafico_matriz(r: dict, tamano: int = 6):
    """Mapa de calor con la probabilidad (%) de cada marcador hasta tamano-1 goles."""
    matriz = r["matriz"][:tamano, :tamano] * 100
    fig, ax = plt.subplots(figsize=(6, 5))
    imagen = ax.imshow(matriz, cmap="Blues")
    for i in range(tamano):
        for j in range(tamano):
            ax.text(j, i, f"{matriz[i, j]:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if matriz[i, j] > matriz.max() * 0.6 else "black")
    ax.set_xlabel(f"Goles {r['visitante']}")
    ax.set_ylabel(f"Goles {r['local']}")
    ax.set_title("Probabilidad de cada marcador (%)")
    fig.colorbar(imagen)
    fig.tight_layout()
    return fig


def grafico_pesos(pesos):
    """Barras con exp(peso) de cada rasgo del modelo (1 = no influye)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    pesos.plot.barh(ax=ax, color=["#c0392b" if v < 1 else "#2471a3" for v in pesos])
    ax.axvline(1, color="grey", lw=0.8)
    ax.set_title("Multiplicador de goles esperados por +1 desviación estándar")
    fig.tight_layout()
    return fig
