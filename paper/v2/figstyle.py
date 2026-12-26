"""One look for every figure of the paper. Colour says who is speaking: observed, control or model."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap as LSC
OBS, CTL, MOD, MOD_L = "#1f77b4", "#7f7f7f", "#ff7f0e", "#ffd3a6"   # observed, control, model (matplotlib tab10), pale model fill
INK, SEC, RULE = "#1c2329", "#59636b", "#c3cace"            # text, secondary text, axes
LAND, COAST = "#e6e3dc", "#a39f95"; SEA = ["#ffffff", "#f1f6f9", "#e2edf3", "#d0e2ec"]; ISO = "#8fb3c7"
OBS_RAMP = LSC.from_list("obs", ["#dceaf4", "#8fbbd9", "#1f77b4", "#0c3a5a"]); CTL_RAMP = LSC.from_list("ctl", ["#ebebeb", "#bfbfbf", "#7f7f7f", "#3d3d3d"])
ONE, TWO = 3.46, 7.09                                       # column widths in inches: 88 and 180 mm
plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": RULE, "axes.linewidth": .6, "xtick.color": RULE, "ytick.color": RULE, "xtick.labelcolor": SEC, "ytick.labelcolor": SEC, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": .6, "ytick.major.width": .6,
    "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e9ecee", "grid.linewidth": .5, "axes.axisbelow": True, "lines.linewidth": 1.4, "svg.fonttype": "path", "svg.hashsalt": "iceberg", "pdf.fonttype": 42, "figure.facecolor": "white", "axes.unicode_minus": True})
HALO = [pe.withStroke(linewidth=2, foreground="white")]
def panel(a, letter, title, x=0, y=1.0, dy=5):
    a.annotate(letter, (x, y), xytext=(0, dy), xycoords="axes fraction", textcoords="offset points", fontsize=9, fontweight="bold", va="bottom"); a.annotate(title, (x, y), xytext=(11, dy), xycoords="axes fraction", textcoords="offset points", fontsize=8, va="bottom")
def save(fig, path):
    for e in ("svg", "pdf"): fig.savefig(f"{path}.{e}")
    fig.savefig(f"{path}.png", dpi=300); plt.close(fig)
