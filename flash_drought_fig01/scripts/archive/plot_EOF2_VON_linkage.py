#!/usr/bin/env python3
"""EOF2-VON linkage figure.
(a) EOF2 pattern map
(b) VON high-year Z500 composite map (for visual comparison)
(c) PC2 vs VON_north scatter (r=+0.54)
(d) PC2 vs VON_freq scatter (r~0, no correlation)
(e) EOF2 tercile → VON_north box plot
(f) EOF2 tercile → VON_freq box plot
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
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import (apply_style, CMAP_DIV, PROJ, despine,
                                sig_label, sig_stars, RC)
import warnings; warnings.filterwarnings("ignore")

apply_style()
plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "axes.titlesize": 15,
                     "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14})

G = 9.80665
YEAR0, YEAR1 = 1982, 2024
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
Z500_FILE = BASE + "/004.Teleconnection/data/ERA5-z500_pentad_19802025.nc"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
OUTD = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
QUALITY_OUT = OUTD + "/FINAL_QUALITY"
SAH_TH, WNP_TH = 12520, 5880
VON_W, VON_E = 115, 145
EOF_DOMAIN = [90, 150, 15, 60]
MAP_DOMAIN = [90, 150, 15, 60]
BOXES = {"Korea": ([125, 130], [33, 38], "#0D47A1"),
         "Japan": ([130, 142], [30, 40], "#1B5E20")}


def roll_lon(da):
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da.sel(longitude=slice(-80, 180))


def setup_map(ax):
    ax.set_extent(MAP_DOMAIN, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F5F3EE", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white", zorder=0)
    ax.coastlines("50m", linewidth=0.55, color="#333", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.35,
                   edgecolor="#777", zorder=5)
    ax.set_xticks([90, 105, 120, 135, 150], crs=PROJ)
    ax.set_yticks([20, 30, 40, 50, 60], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=14, length=4, width=0.8)


def detrend(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)


def main():
    years = np.arange(YEAR0, YEAR1 + 1)

    # ---- EOF2 ----
    print("Computing EOF2...", flush=True)
    ds = xr.open_dataset(Z500_FILE)
    z = (ds.z.sel(time=slice(f"{YEAR0}", f"{YEAR1}"),
                  lat=slice(EOF_DOMAIN[2], EOF_DOMAIN[3]),
                  lon=slice(EOF_DOMAIN[0], EOF_DOMAIN[1])) / G).load()
    ds.close()
    t = pd.to_datetime(z.time.values)
    ja = (t.month >= 7) & (t.month <= 8)
    annual = z.isel(time=ja).groupby("time.year").mean("time").sel(year=slice(YEAR0, YEAR1))
    lats, lons = annual.lat.values, annual.lon.values
    x_ann = annual.values.astype(float)
    clim = np.nanmean(x_ann, axis=0)
    anom_ann = x_ann - clim
    nt, ny, nx = anom_ann.shape
    for j in range(ny):
        for i in range(nx):
            y = anom_ann[:, j, i]; m = np.isfinite(y)
            if m.sum() >= 3:
                sl, ic, *_ = stats.linregress(years[m], y[m])
                anom_ann[m, j, i] = y[m] - (sl * years[m] + ic)

    flat = anom_ann.reshape(nt, ny * nx)
    valid = np.isfinite(flat).all(axis=0)
    weights = np.sqrt(np.cos(np.deg2rad(lats)))[:, None] * np.ones((ny, nx))
    xw = flat[:, valid] * weights.reshape(ny * nx)[valid][None, :]
    xw -= xw.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(xw, full_matrices=False)

    pc2 = u[:, 1] * s[1]
    pc2 = (pc2 - pc2.mean()) / pc2.std(ddof=1)
    pat_flat = np.full(ny * nx, np.nan)
    for idx in np.where(valid)[0]:
        sl, *_ = stats.linregress(pc2, flat[:, idx])
        pat_flat[idx] = sl
    eof2_pat = pat_flat.reshape(ny, nx)
    anchor = eof2_pat[(lats >= 33) & (lats <= 43)][:, (lons >= 115) & (lons <= 145)]
    if np.nanmean(anchor) < 0:
        pc2 *= -1; eof2_pat *= -1
    vf2 = (s[1] ** 2) / np.sum(s ** 2)

    # ---- VON ----
    print("Computing VON...", flush=True)
    all_von = []
    for year in years:
        ds2 = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        data = roll_lon(ds2["z"].sel(level=[200, 500], latitude=slice(80, 5),
                                      time=slice(f"{year}-07-01", f"{year}-08-31")).load())
        ds2.close()
        lats_d = data.latitude.values; lons_d = data.longitude.values
        td = pd.to_datetime(data.time.values)
        yr_von = []
        ps = pd.Timestamp(f"{year}-07-01")
        while ps <= pd.Timestamp(f"{year}-08-26"):
            pe = ps + pd.Timedelta(days=4)
            m = (td >= ps) & (td <= pe)
            if m.sum() == 0:
                ps += pd.Timedelta(days=5); continue
            p = data.isel(time=m).mean("time")
            z2 = (p.sel(level=200) / G).values; z5 = (p.sel(level=500) / G).values
            lm = (lons_d >= VON_W) & (lons_d <= VON_E)
            ov = (z2[:, lm] >= SAH_TH) & (z5[:, lm] >= WNP_TH)
            von_val = np.nan
            if ov.any():
                ra = ov.any(axis=1); ni = np.where(ra)[0]
                if len(ni) > 0: von_val = lats_d[ni[0]]
            yr_von.append(von_val)
            ps += pd.Timedelta(days=5)
        all_von.append(yr_von)

    von_north_ann = np.array([np.nanmean(v) if any(np.isfinite(x) for x in v) else np.nan
                               for v in all_von])
    von_freq_ann = np.array([sum(1 for x in v if np.isfinite(x) and x >= 33)
                              for v in all_von], dtype=float)

    # ---- VON high composite ----
    von_north_dt = detrend(years, von_north_ann)
    q67 = np.nanpercentile(von_north_dt[np.isfinite(von_north_dt)], 67)
    q33 = np.nanpercentile(von_north_dt[np.isfinite(von_north_dt)], 33)
    hi_idx = np.where(np.isfinite(von_north_dt) & (von_north_dt >= q67))[0]
    lo_idx = np.where(np.isfinite(von_north_dt) & (von_north_dt <= q33))[0]
    comp_von = np.nanmean(anom_ann[hi_idx], axis=0) - np.nanmean(anom_ann[lo_idx], axis=0)

    # ---- PLOT ----
    print("Plotting...", flush=True)
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 3, left=0.055, right=0.98, top=0.96, bottom=0.06,
                          hspace=0.35, wspace=0.28)

    vmax = 24
    levels_map = np.linspace(-vmax, vmax, 17)

    # (a) EOF2 pattern
    ax = fig.add_subplot(gs[0, 0], projection=PROJ)
    setup_map(ax)
    cf = ax.contourf(lons, lats, eof2_pat, levels=levels_map, cmap=CMAP_DIV,
                     transform=PROJ, extend="both", zorder=2)
    ax.contour(lons, lats, clim, levels=[5880], colors="#8B1A1A",
               linewidths=1.5, transform=PROJ, zorder=7)
    for nm, (lb, lt, cl) in BOXES.items():
        ax.add_patch(Rectangle((lb[0], lt[0]), lb[1]-lb[0], lt[1]-lt[0],
                                fill=False, lw=1.2, ec=cl, transform=PROJ, zorder=9))
    ax.set_title(f"(a) Z500 EOF2 ({vf2*100:.1f}%)", loc="left",
                 fontweight="bold", pad=5)
    cax = inset_axes(ax, width="78%", height="4%", loc="lower center",
                     bbox_to_anchor=(0, -0.14, 1, 1),
                     bbox_transform=ax.transAxes, borderpad=0)
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([-24, -12, 0, 12, 24])
    cb.set_label("gpm / 1 SD", fontsize=14)
    cb.ax.tick_params(labelsize=14)

    # (b) VON high-low composite
    ax = fig.add_subplot(gs[0, 1], projection=PROJ)
    setup_map(ax)
    cf2 = ax.contourf(lons, lats, comp_von, levels=levels_map, cmap=CMAP_DIV,
                      transform=PROJ, extend="both", zorder=2)
    ax.contour(lons, lats, clim, levels=[5880], colors="#8B1A1A",
               linewidths=1.5, transform=PROJ, zorder=7)
    for nm, (lb, lt, cl) in BOXES.items():
        ax.add_patch(Rectangle((lb[0], lt[0]), lb[1]-lb[0], lt[1]-lt[0],
                                fill=False, lw=1.2, ec=cl, transform=PROJ, zorder=9))
    ax.set_title("(b) VON high \u2212 low composite", loc="left",
                 fontweight="bold", pad=5)
    cax2 = inset_axes(ax, width="78%", height="4%", loc="lower center",
                      bbox_to_anchor=(0, -0.14, 1, 1),
                      bbox_transform=ax.transAxes, borderpad=0)
    cb2 = fig.colorbar(cf2, cax=cax2, orientation="horizontal", extend="both")
    cb2.set_ticks([-24, -12, 0, 12, 24])
    cb2.set_label("gpm", fontsize=14)
    cb2.ax.tick_params(labelsize=14)

    # (c) PC2 vs VON_north scatter
    ax = fig.add_subplot(gs[0, 2])
    m = np.isfinite(pc2) & np.isfinite(von_north_ann)
    pc2_dt = detrend(years[m], pc2[m])
    von_dt = detrend(years[m], von_north_ann[m])
    r, p = stats.pearsonr(pc2_dt, von_dt)
    sc = ax.scatter(pc2_dt, von_dt, c=years[m], cmap="RdYlBu_r",
                    s=42, edgecolors="white", linewidth=0.5, zorder=3,
                    vmin=YEAR0, vmax=YEAR1)
    sl, ic, *_ = stats.linregress(pc2_dt, von_dt)
    xl = np.linspace(pc2_dt.min(), pc2_dt.max(), 50)
    ax.plot(xl, sl * xl + ic, color="#333", lw=2, alpha=0.8, zorder=2)
    ax.axhline(0, color="#bbb", lw=0.6); ax.axvline(0, color="#bbb", lw=0.6)
    ax.text(0.05, 0.95, f"r = {r:+.3f}{sig_stars(p)}\np = {p:.4f}",
            transform=ax.transAxes, fontsize=14, va="top", fontweight="bold",
            color="#333", bbox=dict(facecolor="white", edgecolor="none",
                                    alpha=0.7, boxstyle="round,pad=0.18"))
    ax.set_xlabel("EOF2 PC (detrended)")
    ax.set_ylabel("VON north (\u00b0N, detrended)")
    ax.set_title("(c) EOF2 vs VON extent", loc="left", fontweight="bold", pad=5)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)
    cb3 = plt.colorbar(sc, ax=ax, orientation="vertical", pad=0.02, shrink=0.82)
    cb3.set_label("Year", fontsize=12); cb3.ax.tick_params(labelsize=11)

    # (d) PC2 vs VON_freq scatter
    ax = fig.add_subplot(gs[1, 0])
    m2 = np.isfinite(pc2) & np.isfinite(von_freq_ann)
    pc2_dt2 = detrend(years[m2], pc2[m2])
    freq_dt = detrend(years[m2], von_freq_ann[m2])
    r2, p2 = stats.pearsonr(pc2_dt2, freq_dt)
    ax.scatter(pc2_dt2, freq_dt, c=years[m2], cmap="RdYlBu_r",
               s=42, edgecolors="white", linewidth=0.5, zorder=3,
               vmin=YEAR0, vmax=YEAR1)
    ax.axhline(0, color="#bbb", lw=0.6); ax.axvline(0, color="#bbb", lw=0.6)
    ax.text(0.05, 0.95, f"r = {r2:+.3f} (n.s.)\np = {p2:.4f}",
            transform=ax.transAxes, fontsize=14, va="top", fontweight="bold",
            color="#999", bbox=dict(facecolor="white", edgecolor="none",
                                    alpha=0.7, boxstyle="round,pad=0.18"))
    ax.set_xlabel("EOF2 PC (detrended)")
    ax.set_ylabel("VON frequency (detrended)")
    ax.set_title("(d) EOF2 vs VON frequency", loc="left", fontweight="bold", pad=5)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # (e) EOF2 tercile → VON_north box
    ax = fig.add_subplot(gs[1, 1])
    pc2_q33 = np.percentile(pc2, 33)
    pc2_q67 = np.percentile(pc2, 67)
    t1 = von_north_ann[pc2 <= pc2_q33]
    t2 = von_north_ann[(pc2 > pc2_q33) & (pc2 < pc2_q67)]
    t3 = von_north_ann[pc2 >= pc2_q67]
    t1 = t1[np.isfinite(t1)]; t2 = t2[np.isfinite(t2)]; t3 = t3[np.isfinite(t3)]

    colors = ["#1565C0", "#888888", "#C62828"]
    alphas = [0.30, 0.50, 0.80]
    rng = np.random.default_rng(42)
    for j, (data, pos, col, al, lbl) in enumerate([
        (t1, 0, colors[0], alphas[0], f"T1\n(neg, n={len(t1)})"),
        (t2, 1, colors[1], alphas[1], f"T2\n(mid, n={len(t2)})"),
        (t3, 2, colors[2], alphas[2], f"T3\n(pos, n={len(t3)})"),
    ]):
        if len(data) == 0: continue
        bp = ax.boxplot([data], positions=[pos], widths=0.6, patch_artist=True,
                        showfliers=False, medianprops=dict(color="k", lw=1.3),
                        whiskerprops=dict(lw=0.9, color="k"),
                        capprops=dict(lw=0.9, color="k"))
        bp["boxes"][0].set(fc=col, alpha=al, ec="k", lw=0.9)
        jit = rng.normal(0, 0.06, len(data))
        ax.scatter(np.full(len(data), pos) + jit, data, s=14, color=col,
                   alpha=0.7, edgecolor="white", linewidth=0.3, zorder=4)

    if len(t1) > 0 and len(t3) > 0:
        _, pv = mannwhitneyu(t1, t3, alternative="two-sided")
        ym = max(np.max(t1), np.max(t3)) * 1.02
        ax.text(1, ym, sig_label(pv), ha="center", va="bottom",
                fontsize=14, fontweight="bold")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["T1\n(EOF2\u2212)", "T2\n(mid)", "T3\n(EOF2+)"])
    ax.set_ylabel("VON north (\u00b0N)")
    ax.set_title("(e) EOF2 tercile \u2192 VON extent", loc="left",
                 fontweight="bold", pad=5)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # (f) EOF2 tercile → VON_freq box
    ax = fig.add_subplot(gs[1, 2])
    t1f = von_freq_ann[pc2 <= pc2_q33]
    t2f = von_freq_ann[(pc2 > pc2_q33) & (pc2 < pc2_q67)]
    t3f = von_freq_ann[pc2 >= pc2_q67]

    for j, (data, pos, col, al) in enumerate([
        (t1f, 0, colors[0], alphas[0]),
        (t2f, 1, colors[1], alphas[1]),
        (t3f, 2, colors[2], alphas[2]),
    ]):
        bp = ax.boxplot([data], positions=[pos], widths=0.6, patch_artist=True,
                        showfliers=False, medianprops=dict(color="k", lw=1.3),
                        whiskerprops=dict(lw=0.9, color="k"),
                        capprops=dict(lw=0.9, color="k"))
        bp["boxes"][0].set(fc=col, alpha=al, ec="k", lw=0.9)
        jit = rng.normal(0, 0.06, len(data))
        ax.scatter(np.full(len(data), pos) + jit, data, s=14, color=col,
                   alpha=0.7, edgecolor="white", linewidth=0.3, zorder=4)

    _, pv2 = mannwhitneyu(t1f, t3f, alternative="two-sided")
    ym2 = max(np.max(t1f), np.max(t3f)) * 1.02
    ax.text(1, ym2, sig_label(pv2), ha="center", va="bottom",
            fontsize=14, fontweight="bold")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["T1\n(EOF2\u2212)", "T2\n(mid)", "T3\n(EOF2+)"])
    ax.set_ylabel("VON frequency (pentads/yr)")
    ax.set_title("(f) EOF2 tercile \u2192 VON frequency", loc="left",
                 fontweight="bold", pad=5)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    for ext in ["png", "pdf"]:
        p = f"{QUALITY_OUT}/Fig_EOF2_VON_linkage.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
