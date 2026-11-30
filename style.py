"""style.py — estilo de casa para las figuras del TFG (importar y llamar apply())."""
import warnings
import matplotlib as mpl

# Paleta sobria y con roles semánticos
PALETTE = {
    "ink":     "#20223a",   # texto y ejes
    "blue":    "#2a4d8f",   # primario
    "crimson": "#b4351e",   # acento / régimen inestable
    "teal":    "#0f7f7f",   # secundario
    "gold":    "#c98a1a",   # terciario
    "gray":    "#8a8f99",   # auxiliar / rejilla
}

def apply():
    warnings.filterwarnings("ignore", message="findfont")
    mpl.rcParams.update({
        "figure.figsize": (6.4, 4.2),
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "font.serif": ["CMU Serif", "DejaVu Serif"],   # CMU si está; si no, DejaVu
        "mathtext.fontset": "cm",                       # matemáticas tipo LaTeX
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12.5,
        "axes.edgecolor": PALETTE["ink"],
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": PALETTE["gray"],
        "grid.alpha": 0.16,
        "grid.linewidth": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "legend.frameon": False,
        "legend.fontsize": 11,
        "lines.linewidth": 1.9,
    })
