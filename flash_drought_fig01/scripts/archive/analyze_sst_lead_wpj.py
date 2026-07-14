#!/usr/bin/env python3
"""Lead-lag: does spring NWP SST predict summer WPJ?
Test MAM, AMJ, MJ SST → JA WPJ strength/latitude.
Also test reverse: JA WPJ → SON SST.
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np, pandas as pd, xarray as xr
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fig_style_refined import apply_style, despine

apply_style()
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14})
G = 9.80665; Y0 = 1982; Y1 = 2024
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
SST_DIR = "/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature"
OUT = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)

# SST boxes
SST_BOXES = {
    "NWP (25-40N)": ((25, 40), (120, 160)),
    "Kuroshio (30-40N)": ((30, 40), (140, 170)),
    "Trop WP (5-15N)": ((5, 15), (120, 160)),
    "Subtrop WP (15-25N)": ((15, 25), (120, 160)),
    "Indian Ocean": ((-10, 20), (60, 100)),
    "Nino3.4": ((-5, 5), (-170, -120)),
}

# Month windows to test
WINDOWS = {
    "JFM": [1, 2, 3],
    "FMA": [2, 3, 4],
    "MAM": [3, 4, 5],
    "AMJ": [4, 5, 6],
    "MJJ": [5, 6, 7],
    "JJA": [7, 8],  # simultaneous
    "JAS": [7, 8, 9],  # slightly lagged
    "ASO": [8, 9, 10],  # reverse: summer→fall
    "SON": [9, 10, 11],  # reverse
}


def roll(da):
    return da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")


# ============================================================
# 1. Compute JA WPJ strength and latitude
# ============================================================
print("1. Computing JA WPJ...", flush=True)
wpj_str_ja, wpj_lat_ja = [], []
for y in years:
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    u200 = roll(d.u.sel(level=200, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time")
    d.close()
    u_lats = u200.latitude.values; u_lons = u200.longitude.values
    lat_j = (u_lats >= 30) & (u_lats <= 42); lon_j = (u_lons >= 130) & (u_lons <= 155)
    u_sub = u200.values[np.ix_(lat_j, lon_j)]
    wpj_str_ja.append(float(np.nanmean(u_sub.astype(np.float64))) if not np.isnan(u_sub).all() else np.nan)
    wpj_lat_ja.append(float(u_lats[lat_j][np.argmax(u_sub.mean(axis=1))]))

wpj_str_ja = np.array(wpj_str_ja)
wpj_lat_ja = np.array(wpj_lat_ja)
print(f"   WPJ str mean: {np.nanmean(wpj_str_ja):.1f}, lat mean: {wpj_lat_ja.mean():.1f}")

# ============================================================
# 2. Compute SST for each month window
# ============================================================
print("2. Loading SST for all windows...", flush=True)
sst_by_window = {}
for wname, months in WINDOWS.items():
    sst_box_ts = {}
    for bname, ((la0, la1), (lo0, lo1)) in SST_BOXES.items():
        ts = []
        for y in years:
            vals = []
            for mo in months:
                # Handle year wrap for preceding months
                yr = y if mo <= 8 else y  # all months same year for summer
                if wname in ["JFM", "FMA", "MAM", "AMJ", "MJJ"]:
                    yr = y  # preceding spring of same year
                elif wname in ["ASO", "SON"]:
                    yr = y  # following fall of same year
                f = f"{SST_DIR}/ERA5m_{yr}{mo:02d}.nc"
                if os.path.exists(f):
                    sst = roll(xr.open_dataset(f).sst.squeeze().load())
                    slat = sst.latitude.values; slon = sst.longitude.values
                    lms = (slat >= la0) & (slat <= la1); lmo = (slon >= lo0) & (slon <= lo1)
                    vals.append(float(np.nanmean(sst.values[np.ix_(lms, lmo)])))
            ts.append(np.mean(vals) if vals else np.nan)
        sst_box_ts[bname] = np.array(ts)
    sst_by_window[wname] = sst_box_ts

# ============================================================
# 3. Lead-lag correlations
# ============================================================
print("\n=== LEAD-LAG: SST(window) → JA WPJ strength ===")
print(f"{'Window':>6s}", end="")
for bname in SST_BOXES: print(f" {bname:>18s}", end="")
print()
print("-" * (7 + 19 * len(SST_BOXES)))

results = {}
for wname in ["JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON"]:
    print(f"{wname:>6s}", end="")
    results[wname] = {}
    for bname in SST_BOXES:
        sst_ts = sst_by_window[wname][bname]
        m = np.isfinite(sst_ts) & np.isfinite(wpj_str_ja)
        if m.sum() > 10:
            r, p = stats.pearsonr(sst_ts[m], wpj_str_ja[m])
            sig = "*" if p < 0.05 else " "
            print(f" {r:+.2f}{sig}             ", end="")
            results[wname][bname] = (r, p)
        else:
            print(f"   ---               ", end="")
            results[wname][bname] = (np.nan, np.nan)
    print()

print(f"\n=== LEAD-LAG: SST(window) → JA WPJ latitude ===")
print(f"{'Window':>6s}", end="")
for bname in SST_BOXES: print(f" {bname:>18s}", end="")
print()
print("-" * (7 + 19 * len(SST_BOXES)))

for wname in ["JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA"]:
    print(f"{wname:>6s}", end="")
    for bname in SST_BOXES:
        sst_ts = sst_by_window[wname][bname]
        m = np.isfinite(sst_ts) & np.isfinite(wpj_lat_ja)
        if m.sum() > 10:
            r, p = stats.pearsonr(sst_ts[m], wpj_lat_ja[m])
            sig = "*" if p < 0.05 else " "
            print(f" {r:+.2f}{sig}             ", end="")
        else:
            print(f"   ---               ", end="")
    print()

# ============================================================
# 4. PLOT
# ============================================================
print("\n4. Plotting...", flush=True)
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.subplots_adjust(hspace=0.35, wspace=0.30)

# (a) Lead-lag heatmap: SST → WPJ strength
ax = axes[0, 0]
windows_ord = ["JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON"]
boxes_ord = list(SST_BOXES.keys())
mat = np.full((len(windows_ord), len(boxes_ord)), np.nan)
for wi, wn in enumerate(windows_ord):
    for bi, bn in enumerate(boxes_ord):
        if wn in results and bn in results[wn]:
            mat[wi, bi] = results[wn][bn][0]

im = ax.imshow(mat.T, aspect="auto", cmap="RdBu_r", vmin=-0.6, vmax=0.6)
ax.set_xticks(range(len(windows_ord))); ax.set_xticklabels(windows_ord, fontsize=10)
ax.set_yticks(range(len(boxes_ord))); ax.set_yticklabels(boxes_ord, fontsize=10)
# Add text
for wi in range(len(windows_ord)):
    for bi in range(len(boxes_ord)):
        v = mat[wi, bi]
        if np.isfinite(v):
            wn = windows_ord[wi]; bn = boxes_ord[bi]
            r, p = results[wn][bn]
            txt = f"{v:.2f}" + ("*" if p < 0.05 else "")
            ax.text(wi, bi, txt, ha="center", va="center", fontsize=8,
                    fontweight="bold" if p < 0.05 else "normal")
ax.axvline(4.5, color="#333", lw=2, ls="--")  # JJA boundary
ax.text(2, -0.8, "← SST leads", ha="center", fontsize=10, color="#B22222", fontweight="bold")
ax.text(7, -0.8, "SST lags →", ha="center", fontsize=10, color="#1565C0", fontweight="bold")
ax.set_title("(a) r(SST, JA WPJ strength)\n(* p<0.05)", loc="left", fontweight="bold")
fig.colorbar(im, ax=ax, shrink=0.7)

# (b) Best leading SST scatter: MAM NWP SST → JA WPJ strength
ax = axes[0, 1]
best_window = "MAM"
best_box = "NWP (25-40N)"
sst_lead = sst_by_window[best_window][best_box]
m = np.isfinite(sst_lead) & np.isfinite(wpj_str_ja)
ax.scatter(sst_lead[m], wpj_str_ja[m], s=40, c="#B22222", alpha=0.6, edgecolors="#333", lw=0.5)
sl, ic, r, p, _ = stats.linregress(sst_lead[m], wpj_str_ja[m])
xf = np.linspace(sst_lead[m].min(), sst_lead[m].max(), 50)
ax.plot(xf, sl * xf + ic, color="#B22222", lw=2.5)
sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else " n.s."
ax.text(0.05, 0.95, f"r = {r:+.2f}{sig}\n(p = {p:.4f})", transform=ax.transAxes, va="top",
        fontsize=13, fontweight="bold", color="#B22222",
        bbox=dict(facecolor="white", edgecolor="#B22222", alpha=0.9, pad=3))
ax.set_xlabel(f"{best_window} NWP SST (K)"); ax.set_ylabel("JA WPJ strength (m/s)")
ax.set_title(f"(b) {best_window} NWP SST → JA WPJ\n(spring SST predicts summer jet?)",
             loc="left", fontweight="bold")
despine(ax)

# (c) Seasonal evolution: NWP SST correlation with JA WPJ
ax = axes[1, 0]
for bname, col in [("NWP (25-40N)", "#B22222"), ("Kuroshio (30-40N)", "#2E7D32"),
                    ("Nino3.4", "#1565C0"), ("Trop WP (5-15N)", "#E07A18")]:
    r_vals = []
    for wn in windows_ord:
        if wn in results and bname in results[wn]:
            r_vals.append(results[wn][bname][0])
        else:
            r_vals.append(np.nan)
    ax.plot(range(len(windows_ord)), r_vals, "o-", color=col, lw=2, markersize=6, label=bname)
ax.axhline(0, color="#999", lw=0.8)
ax.axhline(-0.30, color="#999", lw=0.8, ls=":")  # ~p=0.05 threshold
ax.axhline(0.30, color="#999", lw=0.8, ls=":")
ax.axvline(4.5, color="#333", lw=2, ls="--")
ax.set_xticks(range(len(windows_ord))); ax.set_xticklabels(windows_ord)
ax.set_ylabel("Correlation with JA WPJ strength")
ax.set_title("(c) Seasonal evolution of SST-WPJ correlation", loc="left", fontweight="bold")
ax.legend(fontsize=9, frameon=True); despine(ax)

# (d) Same year cross-correlation: NWP SST month vs WPJ
ax = axes[1, 1]
# Monthly SST for NWP, correlate each month with JA WPJ
months_all = list(range(1, 13))
r_str = []; r_lat = []
for mo in months_all:
    ts = []
    for y in years:
        f = f"{SST_DIR}/ERA5m_{y}{mo:02d}.nc"
        if os.path.exists(f):
            sst = roll(xr.open_dataset(f).sst.squeeze().load())
            slat = sst.latitude.values; slon = sst.longitude.values
            lms = (slat >= 25) & (slat <= 40); lmo = (slon >= 120) & (slon <= 160)
            ts.append(float(np.nanmean(sst.values[np.ix_(lms, lmo)])))
        else:
            ts.append(np.nan)
    ts = np.array(ts)
    m = np.isfinite(ts) & np.isfinite(wpj_str_ja)
    r_str.append(stats.pearsonr(ts[m], wpj_str_ja[m])[0] if m.sum() > 10 else np.nan)
    m2 = np.isfinite(ts) & np.isfinite(wpj_lat_ja)
    r_lat.append(stats.pearsonr(ts[m2], wpj_lat_ja[m2])[0] if m2.sum() > 10 else np.nan)

ax.plot(months_all, r_str, "o-", color="#B22222", lw=2.5, markersize=8, label="vs WPJ strength")
ax.plot(months_all, r_lat, "s--", color="#1565C0", lw=2, markersize=7, label="vs WPJ latitude")
ax.axhline(0, color="#999", lw=0.8)
ax.axhline(-0.30, color="#999", lw=0.8, ls=":")
ax.axhline(0.30, color="#999", lw=0.8, ls=":")
ax.axvspan(7, 8, color="#FFE0B2", alpha=0.3, label="JA (target)")
ax.set_xticks(months_all)
ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
ax.set_xlabel("NWP SST month (same year)")
ax.set_ylabel("Correlation with JA WPJ")
ax.set_title("(d) Monthly NWP SST → JA WPJ\n(lead-lag within same year)", loc="left", fontweight="bold")
ax.legend(fontsize=10, frameon=True); despine(ax)

fig.suptitle("Lead-lag analysis: does spring NWP SST predict summer WPJ?",
             fontsize=16, fontweight="bold")

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/analysis_SST_lead_WPJ.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    print(f"Saved: analysis_SST_lead_WPJ.{ext}")
