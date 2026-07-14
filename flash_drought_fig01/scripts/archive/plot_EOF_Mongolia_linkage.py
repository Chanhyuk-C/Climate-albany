#!/usr/bin/env python3
"""EOF-HFD linkage including Mongolia.
Row 1: (a) Detrended EOF2 pattern, (b) PC2 vs Korea+Japan HFD dur
Row 2: (c) Raw EOF1 pattern (trend), (d) PC1(raw) vs Mongolia HFD dur
Shows that different EOF modes drive different regions.
Style: Fig1 exact.
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np, pandas as pd, xarray as xr
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import *
import warnings; warnings.filterwarnings("ignore")

apply_style()
plt.rcParams.update({
    "font.size": 14, "axes.labelsize": 14, "axes.titlesize": 15,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14,
})

G = 9.80665
YEAR0, YEAR1 = 1982, 2025
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
Z500_FILE = BASE + "/004.Teleconnection/data/ERA5-z500_pentad_19802025.nc"
HFD_FILE = BASE + "/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc"
OUTD = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
QUALITY_OUT = OUTD + "/FINAL_QUALITY"
EOF_DOMAIN = [90, 150, 15, 60]
MAP_DOMAIN = [90, 150, 15, 60]

REGIONS_HFD = {
    "Korea": {"lat": slice(33, 38), "lon": slice(125, 130)},
    "Japan": {"lat": slice(30, 40), "lon": slice(130, 142)},
    "Mongolia": {"lat": slice(42, 50), "lon": slice(95, 120)},
}
BOXES = {
    "Korea": ([125, 130], [33, 38], C_KR),
    "Japan": ([130, 142], [30, 40], C_JP),
    "Mongolia": ([95, 120], [42, 50], C_MN),
}


def setup_map(ax):
    ax.set_extent(MAP_DOMAIN, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white", zorder=0)
    ax.coastlines("50m", linewidth=0.55, color="#333333", zorder=4)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.28,
                   edgecolor="#777777", zorder=4)
    ax.set_xticks([90, 105, 120, 135, 150], crs=PROJ)
    ax.set_yticks([20, 30, 40, 50, 60], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=14, length=4, width=0.8, direction="out")


def detrend(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)


def zscore(y):
    return (y - np.nanmean(y)) / np.nanstd(y, ddof=1)


def main():
    years = np.arange(YEAR0, YEAR1 + 1)

    # ---- Load Z500 ----
    print("Loading Z500...", flush=True)
    ds = xr.open_dataset(Z500_FILE)
    z = (ds.z.sel(time=slice(f"{YEAR0}", f"{YEAR1}"),
                  lat=slice(EOF_DOMAIN[2], EOF_DOMAIN[3]),
                  lon=slice(EOF_DOMAIN[0], EOF_DOMAIN[1])) / G).load()
    ds.close()
    t = pd.to_datetime(z.time.values)
    ja = (t.month >= 7) & (t.month <= 8)
    annual = z.isel(time=ja).groupby("time.year").mean("time").sel(year=slice(YEAR0, YEAR1))
    lats, lons = annual.lat.values, annual.lon.values
    ny, nx = len(lats), len(lons)
    x_ann = annual.values.astype(float)
    clim = np.nanmean(x_ann, axis=0)
    anom_raw = x_ann - clim
    nt = len(years)

    # ---- Raw EOF (for Mongolia/PC1) ----
    print("Computing Raw EOF1...", flush=True)
    flat_raw = anom_raw.reshape(nt, ny * nx)
    valid = np.isfinite(flat_raw).all(axis=0)
    weights = np.sqrt(np.cos(np.deg2rad(lats)))[:, None] * np.ones((ny, nx))
    wflat = weights.reshape(ny * nx)
    xw_raw = flat_raw[:, valid] * wflat[valid][None, :]
    xw_raw -= xw_raw.mean(axis=0, keepdims=True)
    u_raw, s_raw, vt_raw = np.linalg.svd(xw_raw, full_matrices=False)

    pc1_raw = u_raw[:, 0] * s_raw[0]
    pc1_raw = (pc1_raw - pc1_raw.mean()) / pc1_raw.std(ddof=1)
    pat1_flat = np.full(ny * nx, np.nan)
    for idx in np.where(valid)[0]:
        sl, *_ = stats.linregress(pc1_raw, flat_raw[:, idx])
        pat1_flat[idx] = sl
    pat1 = pat1_flat.reshape(ny, nx)
    if np.nanmean(pat1) < 0:
        pc1_raw *= -1; pat1 *= -1
    vf1 = (s_raw[0] ** 2) / np.sum(s_raw ** 2)

    # ---- Detrended EOF2 ----
    print("Computing Detrended EOF2...", flush=True)
    anom_dt = anom_raw.copy()
    for j in range(ny):
        for i in range(nx):
            y = anom_dt[:, j, i]; m = np.isfinite(y)
            if m.sum() >= 3:
                sl, ic, *_ = stats.linregress(years[m], y[m])
                anom_dt[m, j, i] = y[m] - (sl * years[m] + ic)

    flat_dt = anom_dt.reshape(nt, ny * nx)
    xw_dt = flat_dt[:, valid] * wflat[valid][None, :]
    xw_dt -= xw_dt.mean(axis=0, keepdims=True)
    u_dt, s_dt, vt_dt = np.linalg.svd(xw_dt, full_matrices=False)

    pc2_dt = u_dt[:, 1] * s_dt[1]
    pc2_dt = (pc2_dt - pc2_dt.mean()) / pc2_dt.std(ddof=1)
    pat2_flat = np.full(ny * nx, np.nan)
    for idx in np.where(valid)[0]:
        sl, *_ = stats.linregress(pc2_dt, flat_dt[:, idx])
        pat2_flat[idx] = sl
    pat2 = pat2_flat.reshape(ny, nx)
    anchor = pat2[(lats >= 33) & (lats <= 43)][:, (lons >= 115) & (lons <= 145)]
    if np.nanmean(anchor) < 0:
        pc2_dt *= -1; pat2 *= -1
    vf2 = (s_dt[1] ** 2) / np.sum(s_dt ** 2)

    # ---- HFD duration ----
    print("Loading HFD...", flush=True)
    ds = xr.open_dataset(HFD_FILE)
    hfd = ds["HFD"].sel(time=slice(f"{YEAR0}", f"{YEAR1}")).load(); ds.close()
    times = pd.to_datetime(hfd.time.values)
    ja2 = (times.month >= 7) & (times.month <= 8)
    hfd_ja = hfd.isel(time=ja2); ja_times = times[ja2]

    hfd_dur = {}
    for rn, bx in REGIONS_HFD.items():
        h = hfd_ja.sel(lat=bx["lat"], lon=bx["lon"])
        vals = []
        for yr in years:
            vals.append((h.isel(time=ja_times.year == yr).values > 0.5).sum(0).mean())
        hfd_dur[rn] = np.array(vals)

    # ---- PLOT: 2×2 ----
    print("Plotting...", flush=True)
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(2, 2, left=0.06, right=0.98, top=0.96, bottom=0.06,
                          hspace=0.38, wspace=0.22)

    vmax = 25
    levels = np.linspace(-vmax, vmax, 17)

    # (a) Detrended EOF2 pattern
    ax = fig.add_subplot(gs[0, 0], projection=PROJ)
    setup_map(ax)
    cf = ax.contourf(lons, lats, pat2, levels=levels, cmap=CMAP_DIV,
                     transform=PROJ, extend="both", zorder=2)
    ax.contour(lons, lats, clim, levels=[5880], colors="#8B1A1A",
               linewidths=1.5, transform=PROJ, zorder=7)
    for nm, (lb, lt, cl) in BOXES.items():
        ax.add_patch(Rectangle((lb[0], lt[0]), lb[1]-lb[0], lt[1]-lt[0],
                                fill=False, lw=1.2, ec=cl, transform=PROJ, zorder=9))
    ax.set_title(f"(a) Detrended Z500 EOF2 ({vf2*100:.1f}%)", loc="left",
                 fontweight="bold", pad=5)
    cax = inset_axes(ax, width="78%", height="4%", loc="lower center",
                     bbox_to_anchor=(0, -0.14, 1, 1),
                     bbox_transform=ax.transAxes, borderpad=0)
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([-25, -12, 0, 12, 25])
    cb.set_label("gpm / 1 SD", fontsize=14); cb.ax.tick_params(labelsize=14)

    # (b) PC2 vs Korea+Japan HFD
    ax = fig.add_subplot(gs[0, 1])
    kj_dur = (hfd_dur["Korea"] + hfd_dur["Japan"]) / 2
    pc2d = detrend(years, pc2_dt)
    kjd = detrend(years, kj_dur)
    r, p = stats.pearsonr(pc2d, kjd)
    for rn, col in [("Korea", C_KR), ("Japan", C_JP)]:
        zy = zscore(detrend(years, hfd_dur[rn]))
        sm = pd.Series(zy, index=years).rolling(5, center=True, min_periods=2).mean()
        ax.plot(years, zy, color=col, lw=1.0, alpha=0.3)
        ax.plot(sm.index, sm.values, color=col, lw=2.5,
                label=f"{rn} dur. r={stats.pearsonr(pc2d, detrend(years, hfd_dur[rn]))[0]:.2f}")
    pcsm = pd.Series(pc2_dt, index=years).rolling(5, center=True, min_periods=2).mean()
    ax.plot(pcsm.index, pcsm.values, color="#111", lw=2, ls="--", label="PC2 5-yr")
    ax.axhline(0, color="#bbb", lw=0.65)
    ax.set_xlim(YEAR0 - 1, YEAR1 + 1)
    ax.set_ylabel("Detrended standardized value")
    ax.set_title("(b) Detrended PC2 vs Korea/Japan HFD", loc="left",
                 fontweight="bold", pad=5)
    ax.legend(frameon=False, fontsize=14, loc="lower left", handlelength=1.5)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # (c) Raw EOF1 pattern (trend)
    ax = fig.add_subplot(gs[1, 0], projection=PROJ)
    setup_map(ax)
    vmax1 = 30
    levels1 = np.linspace(-vmax1, vmax1, 17)
    cf1 = ax.contourf(lons, lats, pat1, levels=levels1, cmap=CMAP_DIV,
                      transform=PROJ, extend="both", zorder=2)
    ax.contour(lons, lats, clim, levels=[5880], colors="#8B1A1A",
               linewidths=1.5, transform=PROJ, zorder=7)
    for nm, (lb, lt, cl) in BOXES.items():
        ax.add_patch(Rectangle((lb[0], lt[0]), lb[1]-lb[0], lt[1]-lt[0],
                                fill=False, lw=1.2, ec=cl, transform=PROJ, zorder=9))
    ax.set_title(f"(c) Raw Z500 EOF1 ({vf1*100:.1f}%, trend mode)", loc="left",
                 fontweight="bold", pad=5)
    cax1 = inset_axes(ax, width="78%", height="4%", loc="lower center",
                      bbox_to_anchor=(0, -0.14, 1, 1),
                      bbox_transform=ax.transAxes, borderpad=0)
    cb1 = fig.colorbar(cf1, cax=cax1, orientation="horizontal", extend="both")
    cb1.set_ticks([-30, -15, 0, 15, 30])
    cb1.set_label("gpm / 1 SD", fontsize=14); cb1.ax.tick_params(labelsize=14)

    # (d) PC1(raw) vs Mongolia HFD
    ax = fig.add_subplot(gs[1, 1])
    zy_mon = zscore(hfd_dur["Mongolia"])
    r_mon, p_mon = stats.pearsonr(pc1_raw, hfd_dur["Mongolia"])
    sm_mon = pd.Series(zy_mon, index=years).rolling(5, center=True, min_periods=2).mean()
    ax.plot(years, zy_mon, color=C_MN, lw=1.0, alpha=0.3)
    ax.plot(sm_mon.index, sm_mon.values, color=C_MN, lw=2.5,
            label=f"Mongolia dur. r={r_mon:.2f}")
    pcsm1 = pd.Series(pc1_raw, index=years).rolling(5, center=True, min_periods=2).mean()
    ax.plot(pcsm1.index, pcsm1.values, color="#111", lw=2, ls="--", label="PC1(raw) 5-yr")
    ax.axhline(0, color="#bbb", lw=0.65)
    ax.set_xlim(YEAR0 - 1, YEAR1 + 1)
    ax.set_xlabel("Year")
    ax.set_ylabel("Standardized value")
    ax.set_title("(d) Raw PC1 (trend) vs Mongolia HFD", loc="left",
                 fontweight="bold", pad=5)
    ax.text(0.03, 0.95, f"raw r={r_mon:.2f}{sig_stars(p_mon)}\np={p_mon:.4f}",
            transform=ax.transAxes, fontsize=14, va="top", fontweight="bold",
            color=C_MN,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7,
                      boxstyle="round,pad=0.18"))
    ax.legend(frameon=False, fontsize=14, loc="lower left", handlelength=1.5)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    for ext in ["png", "pdf"]:
        p = f"{QUALITY_OUT}/Fig_EOF_HFD_linkage_all_regions.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
