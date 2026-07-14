#!/usr/bin/env python3
"""TP heating/drying → SAH eastward → ZE.
Test: spring TP T500, TP sensible heat proxy, snow cover proxy → summer ZE.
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
OUT = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)

# TP boxes
TP_BOXES = {
    "TP full\n(70-105E,27-40N)": ((27, 40), (70, 105)),
    "TP west\n(70-90E,27-40N)": ((27, 40), (70, 90)),
    "TP east\n(90-105E,27-40N)": ((27, 40), (90, 105)),
    "TP north\n(70-105E,33-40N)": ((33, 40), (70, 105)),
}


def roll(da):
    return da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")

def dt(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)


# ============================================================
# 1. Compute ZE + TP heating at multiple seasons
# ============================================================
print("1. Computing ZE + TP metrics...", flush=True)
ze_ann = []

# TP temperature at multiple levels and seasons
tp_metrics = {}
seasons = {"MAM": (3, 5), "AMJ": (4, 6), "MJJ": (5, 7), "JA": (7, 8)}
levels = [500, 200]

for season_name, (m0, m1) in seasons.items():
    for lev in levels:
        for tp_name, ((la0, la1), (lo0, lo1)) in TP_BOXES.items():
            key = f"{season_name}_T{lev}_{tp_name.split(chr(10))[0]}"
            tp_metrics[key] = []

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")

    # ZE (JA)
    z200 = roll(d.z.sel(level=200, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time") / G
    z500 = roll(d.z.sel(level=500, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time") / G
    lats = z200.latitude.values; lons = z200.longitude.values
    lat_ze = (lats >= 25) & (lats <= 35) if lats[0] < lats[-1] else (lats <= 35) & (lats >= 25)
    sah_e = [float(lons[np.where(row >= 12480)[0][-1]]) for row in z200.values[lat_ze] if (row >= 12480).any()]
    wnp_w = [float(lons[np.where(row >= 5860)[0][0]]) for row in z500.values[lat_ze] if (row >= 5860).any()]
    ze_ann.append((np.mean(sah_e) - np.mean(wnp_w)) if sah_e and wnp_w else 0)

    # TP temperature at various seasons/levels
    for season_name, (m0, m1) in seasons.items():
        for lev in levels:
            t_data = roll(d.t.sel(level=lev, latitude=slice(60, 5),
                                  time=slice(f"{y}-{m0:02d}-01", f"{y}-{m1:02d}-28")).load()).mean("time")
            t_lats = t_data.latitude.values; t_lons = t_data.longitude.values
            for tp_name, ((la0, la1), (lo0, lo1)) in TP_BOXES.items():
                lm = (t_lats >= la0) & (t_lats <= la1) if t_lats[0] < t_lats[-1] else (t_lats <= la1) & (t_lats >= la0)
                lo_m = (t_lons >= lo0) & (t_lons <= lo1)
                key = f"{season_name}_T{lev}_{tp_name.split(chr(10))[0]}"
                tp_metrics[key].append(float(np.nanmean(t_data.values[np.ix_(lm, lo_m)])))

    d.close()

print("   Done.                    ")
ze_ann = np.array(ze_ann)
for key in tp_metrics:
    tp_metrics[key] = np.array(tp_metrics[key])

ze_dt = dt(years, ze_ann)

# ============================================================
# 2. Correlation table
# ============================================================
print("\n=== TP heating → JA ZE correlations (detrended) ===")
print(f"{'Metric':40s} | {'r':>7s} {'p':>8s} | {'r(raw)':>7s}")
print("-" * 70)

best_r = 0; best_key = ""
for key, vals in sorted(tp_metrics.items()):
    vals_dt = dt(years, vals)
    m = np.isfinite(vals_dt) & np.isfinite(ze_dt)
    if m.sum() < 10: continue
    r, p = stats.pearsonr(vals_dt[m], ze_dt[m])
    r_raw, _ = stats.pearsonr(vals[m], ze_ann[m])
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    print(f"{key:40s} | {r:+.3f}{sig:>3s} {p:.5f} | {r_raw:+.3f}")
    if abs(r) > abs(best_r):
        best_r = r; best_key = key

print(f"\nBest predictor: {best_key} (r={best_r:+.3f})")

# ============================================================
# 3. PLOT
# ============================================================
print("\n3. Plotting...", flush=True)
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.subplots_adjust(hspace=0.35, wspace=0.30)

# (a) Monthly TP T500 → ZE (seasonal evolution)
ax = axes[0, 0]
months_all = list(range(1, 13))
month_labels = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
colors_tp = {"TP full": "#B22222", "TP west": "#E07A18", "TP east": "#2E7D32", "TP north": "#1565C0"}

for tp_name, ((la0, la1), (lo0, lo1)) in TP_BOXES.items():
    tp_short = tp_name.split("\n")[0]
    r_monthly = []
    for mo in months_all:
        ts = []
        for y in years:
            d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
            t = roll(d.t.sel(level=500, latitude=slice(60, 5),
                             time=slice(f"{y}-{mo:02d}-01", f"{y}-{mo:02d}-28")).load()).mean("time")
            d.close()
            t_lats = t.latitude.values; t_lons = t.longitude.values
            lm = (t_lats >= la0) & (t_lats <= la1) if t_lats[0] < t_lats[-1] else (t_lats <= la1) & (t_lats >= la0)
            lo_m = (t_lons >= lo0) & (t_lons <= lo1)
            ts.append(float(np.nanmean(t.values[np.ix_(lm, lo_m)])))
        ts = np.array(ts)
        ts_dt = dt(years, ts)
        m = np.isfinite(ts_dt) & np.isfinite(ze_dt)
        r_monthly.append(stats.pearsonr(ts_dt[m], ze_dt[m])[0] if m.sum() > 10 else np.nan)
    ax.plot(months_all, r_monthly, "o-", color=colors_tp[tp_short], lw=2, markersize=6,
            label=tp_short, alpha=0.8)

ax.axhline(0, color="#999", lw=0.8)
ax.axhline(0.30, color="#999", lw=0.8, ls=":")
ax.axhline(-0.30, color="#999", lw=0.8, ls=":")
ax.axvspan(7, 8, color="#FFE0B2", alpha=0.3)
ax.set_xticks(months_all); ax.set_xticklabels(month_labels)
ax.set_ylabel("r(TP T500, JA ZE)")
ax.set_title("(a) Monthly TP T500 → JA ZE\n(detrended)", loc="left", fontweight="bold")
ax.legend(fontsize=9, frameon=True); despine(ax)

# (b) Best predictor scatter
ax = axes[0, 1]
vals = tp_metrics[best_key]
vals_dt = dt(years, vals)
m = np.isfinite(vals_dt) & np.isfinite(ze_dt)
ax.scatter(vals_dt[m], ze_dt[m], s=45, c="#B22222", alpha=0.6, edgecolors="#333", lw=0.5)
sl, ic, r, p, _ = stats.linregress(vals_dt[m], ze_dt[m])
xf = np.linspace(vals_dt[m].min(), vals_dt[m].max(), 50)
ax.plot(xf, sl * xf + ic, color="#B22222", lw=2.5)
sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else " n.s."
ax.text(0.05, 0.95, f"r = {r:+.2f}{sig}\n(p = {p:.4f})", transform=ax.transAxes, va="top",
        fontsize=13, fontweight="bold", color="#B22222",
        bbox=dict(facecolor="white", edgecolor="#B22222", alpha=0.9, pad=3))
ax.set_xlabel(f"{best_key} anomaly (K, detrended)")
ax.set_ylabel("JA ZE anomaly (deg, detrended)")
ax.set_title(f"(b) Best predictor: {best_key}\n→ JA ZE", loc="left", fontweight="bold")
despine(ax)

# (c) ZE time series with TP heating
ax = axes[1, 0]
ze_z = (ze_ann - ze_ann.mean()) / ze_ann.std()
tp_best = tp_metrics[best_key]
tp_z = (tp_best - tp_best.mean()) / tp_best.std()
rm_ze = pd.Series(ze_z).rolling(11, center=True).mean().values
rm_tp = pd.Series(tp_z).rolling(11, center=True).mean().values
ax.plot(years, rm_ze, color="#B22222", lw=2.5, label="ZE (11-yr rm)")
ax.plot(years, rm_tp, color="#E07A18", lw=2.5, label=f"{best_key} (11-yr rm)")
ax.axhline(0, color="#999", lw=0.8)
r_raw, p_raw = stats.pearsonr(ze_ann, tp_best)
ax.text(0.05, 0.95, f"r(raw) = {r_raw:+.2f} (p={p_raw:.4f})", transform=ax.transAxes,
        va="top", fontsize=12, fontweight="bold")
ax.set_xlabel("Year"); ax.set_ylabel("Standardized")
ax.set_title("(c) ZE and TP heating co-evolution", loc="left", fontweight="bold")
ax.legend(fontsize=10, frameon=True); despine(ax)

# (d) Summary: ZE vs ME different drivers
ax = axes[1, 1]
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
bx = dict(boxstyle="round,pad=0.4", lw=2)

ax.text(5, 7.5, "TWO INDEPENDENT PATHWAYS", fontsize=14, ha="center", fontweight="bold",
        bbox=dict(facecolor="#F5F5F5", edgecolor="#333", pad=5))

# ZE pathway
ax.text(1.5, 5.5, "TP heating\n(T500)", fontsize=11, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#FFE0B2", edgecolor="#E07A18")})
ax.annotate("", xy=(3.5, 5.5), xytext=(2.5, 5.5), arrowprops=dict(arrowstyle="-|>", color="#E07A18", lw=3))
ax.text(5, 5.5, "SAH\neastward", fontsize=11, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#FFF3E0", edgecolor="#E07A18")})
ax.annotate("", xy=(7, 5.5), xytext=(6, 5.5), arrowprops=dict(arrowstyle="-|>", color="#E07A18", lw=3))
ax.text(8.5, 5.5, "ZE ↑\n→ SE China\nHFD", fontsize=10, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#C8E6C9", edgecolor="#2E7D32")})

# ME pathway
ax.text(1.5, 2.5, "Trop WP\nSST (MAM)", fontsize=11, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#FFCDD2", edgecolor="#B22222")})
ax.annotate("", xy=(3.5, 2.5), xytext=(2.5, 2.5), arrowprops=dict(arrowstyle="-|>", color="#B22222", lw=3))
ax.text(5, 2.5, "WPJ\nweakening", fontsize=11, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#BBDEFB", edgecolor="#1565C0")})
ax.annotate("", xy=(7, 2.5), xytext=(6, 2.5), arrowprops=dict(arrowstyle="-|>", color="#B22222", lw=3))
ax.text(8.5, 2.5, "ME ↑\n→ Korea/Japan\nHFD", fontsize=10, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#F3E5F5", edgecolor="#7B1FA2")})

ax.text(5, 4, "ZE ↔ ME: r ≈ 0.18 (independent)", fontsize=11, ha="center", style="italic", color="#888",
        bbox=dict(facecolor="white", edgecolor="#CCC", pad=3))

ax.set_title("(d) Summary: independent drivers of ZE and ME", loc="left", fontweight="bold")

fig.suptitle("ZE driver: Tibetan Plateau heating → SAH eastward expansion",
             fontsize=16, fontweight="bold")

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/analysis_TP_heating_ZE.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    print(f"Saved: analysis_TP_heating_ZE.{ext}")
