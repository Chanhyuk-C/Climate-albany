"""Common style module for all figures. Import in each Fig script."""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import matplotlib.patheffects as pe

# ============================================================
# GLOBAL STYLE
# ============================================================
mpl.rcParams['axes.linewidth'] = 2
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica','Arial','DejaVu Sans'],
    'font.size': 14,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.facecolor': 'white',
})
FONT = {'size': 16}  # for ax.set_title fontdict

# ============================================================
# COLORS
# ============================================================
C_SE, C_KR, C_JP, C_EA = '#b94846', '#3670a0', '#4a9e6e', '#1a1a1a'
C_P1, C_P2 = '#6a9ec7', '#cd5c5c'
RC = {'SE China': C_SE, 'Korea': C_KR, 'Japan': C_JP}

RBOXES = {
    'SE China':    ([105,122], [22,32], C_SE),
    'Korean Pen.': ([125,130], [33,38], C_KR),
    'Japan':       ([130,142], [30,40], C_JP),
}

# ============================================================
# COLORMAPS
# ============================================================
# Diverging: blue-white-red (for circulation anomalies, trends)
_cb = plt.cm.RdYlBu_r(np.linspace(0.1, 0.44, 50))
_cw = plt.cm.Greys(np.linspace(0, 0.02, 8))
_cr = plt.cm.RdYlBu_r(np.linspace(0.56, 0.99, 50))
CMAP_DIV = mcolors.LinearSegmentedColormap.from_list("bwr", np.vstack((_cb, _cw, _cr)))

# SM diverging: red=dry(negative), blue=wet(positive)
_sb = plt.cm.RdYlBu(np.linspace(0.01, 0.44, 50))
_sw = plt.cm.Greys(np.linspace(0, 0.02, 8))
_sr = plt.cm.RdYlBu(np.linspace(0.56, 0.99, 50))
CMAP_SM = mcolors.LinearSegmentedColormap.from_list("sm", np.vstack((_sb, _sw, _sr)))

# Sequential cmaps
CMAP_SAH = LinearSegmentedColormap.from_list('sah',
    ['#ffffff','#fff3e0','#ffe0b2','#ffb74d','#fb8c00','#e65100','#bf360c'])
CMAP_WNP = LinearSegmentedColormap.from_list('wnp',
    ['#ffffff','#e3f2fd','#bbdefb','#64b5f6','#2196f3','#1565c0','#0d47a1'])
CMAP_SUB = LinearSegmentedColormap.from_list('sub',
    ['#ffffff','#f3e5f5','#ce93d8','#ab47bc','#7b1fa2','#4a148c'])
CMAP_HDI = LinearSegmentedColormap.from_list('hdi',
    ['#ffffff','#fff9c4','#ffe082','#ffb74d','#ff8a65','#e53935','#b71c1c'])
CMAP_HFD = plt.cm.YlOrRd


# ============================================================
# MAP SETUP
# ============================================================
def ax_map(ax, extent=[97, 147, 19, 47]):
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=1, zorder=2)
    ax.add_feature(cfeature.BORDERS.with_scale('50m'), linewidth=0.6, edgecolor='k', zorder=2)
    ax.add_feature(cfeature.OCEAN, facecolor='white', zorder=1)
    ax.add_feature(cfeature.LAND, facecolor='#f0efeb', zorder=0)
    ax.set_xticks([100, 110, 120, 130, 140], crs=ccrs.PlateCarree())
    ax.set_yticks([20, 30, 40], crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(which='major', length=5, width=1.5, direction='in', labelsize=12)
    ax.tick_params(which='minor', length=3, width=1.1, direction='in')


def add_boxes(ax, with_label=True, fontsize=9, lw=2):
    offsets = {'SE China': (0, -3.5), 'Korean Pen.': (-5, 3), 'Japan': (2, 3)}
    for name, (lo, la, c) in RBOXES.items():
        ax.plot([lo[0],lo[1],lo[1],lo[0],lo[0]],
                [la[0],la[0],la[1],la[1],la[0]],
                color=c, lw=lw, transform=ccrs.PlateCarree(), zorder=5)
        if with_label:
            dx, dy = offsets[name]
            ax.text(lo[1]+dx, la[1]+dy, name, fontsize=fontsize, color=c,
                    fontweight='bold', transform=ccrs.PlateCarree(), zorder=6,
                    path_effects=[pe.withStroke(linewidth=2.5, foreground='white')])


def despine(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def sigstr(p):
    if p < 0.001: return '***'
    if p < 0.01: return '**'
    if p < 0.05: return '*'
    return ''


def add_colorbar(fig, cf, x0, y0, width, height, ticks=None, label=''):
    cb_ax = fig.add_axes([x0, y0, width, height])
    cb = fig.colorbar(cf, cax=cb_ax, orientation='horizontal', ticks=ticks)
    cb.ax.tick_params(direction='in', length=8, width=1, labelsize=11)
    cb.outline.set_linewidth(1)
    if label:
        cb.ax.text(1.02, 0.5, label, transform=cb.ax.transAxes,
                   fontsize=11, ha='left', va='center')
    return cb
