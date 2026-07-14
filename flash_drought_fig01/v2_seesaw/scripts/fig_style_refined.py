"""Shared style module — extracted from refine_hfd_eof_characteristics.py"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from scipy import stats

PROJ = ccrs.PlateCarree()
C_P1, C_P2 = "#5B9BD5", "#C44E52"
C_TREND = "#1A1A1A"
C_CP = "#E67E22"
C_SE, C_KR, C_JP, C_MN = "#B71C1C", "#0D47A1", "#1B5E20", "#333333"
RC = {"SE China": C_SE, "Korea": C_KR, "Japan": C_JP, "Mongolia": C_MN}

REGION_BOXES = {
    "SE China": ([105, 122], [25, 35], C_SE),
    "Korean Pen.": ([125, 130], [33, 38], C_KR),
    "Japan": ([130, 142], [30, 40], C_JP),
    "Mongolia": ([85, 110], [42, 50], C_MN),
}

def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
        "axes.linewidth": 0.75,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "legend.fontsize": 7, "legend.frameon": False,
        "figure.dpi": 150, "savefig.dpi": 450,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "mathtext.default": "regular",
    })

def make_cmap_div():
    b = plt.cm.RdYlBu_r(np.linspace(0.08, 0.43, 56))
    w = np.ones((10, 4))
    r = plt.cm.RdYlBu_r(np.linspace(0.57, 0.98, 56))
    return mcolors.LinearSegmentedColormap.from_list("div", np.vstack([b, w, r]))

def make_cmap_sm():
    b = plt.cm.RdYlBu(np.linspace(0.01, 0.43, 56))
    w = np.ones((10, 4))
    r = plt.cm.RdYlBu(np.linspace(0.57, 0.99, 56))
    return mcolors.LinearSegmentedColormap.from_list("sm", np.vstack([b, w, r]))

CMAP_DIV = make_cmap_div()
CMAP_SM = make_cmap_sm()
CMAP_SAH = mcolors.LinearSegmentedColormap.from_list("sah",
    ["#fff","#fff3e0","#ffe0b2","#ffb74d","#fb8c00","#e65100","#bf360c"])
CMAP_WNP = mcolors.LinearSegmentedColormap.from_list("wnp",
    ["#fff","#e3f2fd","#bbdefb","#64b5f6","#2196f3","#1565c0","#0d47a1"])
CMAP_SUB = mcolors.LinearSegmentedColormap.from_list("sub",
    ["#fff","#f3e5f5","#ce93d8","#ab47bc","#7b1fa2","#4a148c"])
CMAP_HDI = mcolors.LinearSegmentedColormap.from_list("hdi",
    ["#fff","#fff9c4","#ffe082","#ffb74d","#ff8a65","#e53935","#b71c1c"])

def sig_label(p):
    if p < 0.001: return "***"
    if p < 0.01: return "**"
    if p < 0.05: return "*"
    return "n.s."

def sig_stars(p):
    s = sig_label(p)
    return "" if s == "n.s." else s

def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(top=False, right=False, direction="out")

def setup_map(ax, extent=[72, 150, 10, 65]):
    ax.set_extent(extent, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white", zorder=0)
    ax.coastlines("50m", linewidth=0.55, color="#333333", zorder=4)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.28, edgecolor="#777777", zorder=4)
    ax.set_xticks([80, 100, 120, 140], crs=PROJ)
    ax.set_yticks([20, 30, 40, 50, 60], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=7, length=3, width=0.65, direction="out")
    gl = ax.gridlines(draw_labels=False, linewidth=0.2, color="#BEBEBE", alpha=0.45)
    gl.xlocator = mticker.FixedLocator([80, 100, 120, 140])
    gl.ylocator = mticker.FixedLocator([20, 30, 40, 50, 60])

def add_region_boxes(ax):
    offsets = {"SE China": (0.6, -3.3), "Korean Pen.": (-9.5, 1.8),
               "Japan": (1.0, 1.8), "Mongolia": (-0.3, 1.8)}
    for name, (lon, lat, color) in REGION_BOXES.items():
        ax.plot([lon[0],lon[1],lon[1],lon[0],lon[0]],
                [lat[0],lat[0],lat[1],lat[1],lat[0]],
                color=color, lw=0.95, transform=PROJ, zorder=6)
        dx, dy = offsets[name]
        ax.text(lon[1]+dx, lat[1]+dy, name, color=color, fontsize=5.8,
                fontweight="bold", transform=PROJ, zorder=7,
                path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])

def add_boxes_notext(ax):
    for name, (lon, lat, color) in REGION_BOXES.items():
        ax.plot([lon[0],lon[1],lon[1],lon[0],lon[0]],
                [lat[0],lat[0],lat[1],lat[1],lat[0]],
                color="k", lw=0.8, transform=PROJ, zorder=6)

def pettitt_test(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    ranks = stats.rankdata(x)
    k_stats = np.array([2*np.sum(ranks[:t+1])-(t+1)*(n+1) for t in range(n)])
    k_abs = np.abs(k_stats)
    cp_idx = int(np.argmax(k_abs))
    k = float(k_abs[cp_idx])
    p = 2.0*np.exp((-6.0*k*k)/(n**3+n**2))
    return cp_idx, min(max(p,0.0),1.0)
