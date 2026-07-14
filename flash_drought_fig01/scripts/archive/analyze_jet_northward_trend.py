#!/usr/bin/env python3
"""EAJ/WPJ northward trend analysis:
1. Time series of jet latitude (1982-2024)
2. Trend + regime shift detection
3. SST/circulation drivers of jet northward shift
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
G = 9.80665
Y0, Y1 = 1982, 2024
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
SST_DIR = "/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature"
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)

EAJ_LON = (80, 130)
WPJ_LON = (130, 170)


def roll(da):
    return da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")


# ============================================================
# 1. Compute annual jet latitude + strength
# ============================================================
print("1. Computing jet metrics...", flush=True)
eaj_lat, eaj_str = [], []
wpj_lat, wpj_str = [], []

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    u200 = roll(d.u.sel(level=200, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time")
    d.close()
    u_lats = u200.latitude.values
    u_lons = u200.longitude.values

    for jet_lon, lat_list, str_list in [(EAJ_LON, eaj_lat, eaj_str),
                                         (WPJ_LON, wpj_lat, wpj_str)]:
        lon_j = (u_lons >= jet_lon[0]) & (u_lons <= jet_lon[1])
        lat_j = (u_lats >= 25) & (u_lats <= 55)
        u_sub = u200.values[np.ix_(lat_j, lon_j)]
        u_zonal = u_sub.mean(axis=1)
        lat_list.append(float(u_lats[lat_j][np.argmax(u_zonal)]))
        u_f64 = u_sub.astype(np.float64)
        str_list.append(float(np.nanmean(u_f64)) if not np.isnan(u_f64).all() else np.nan)

print("   Done.                    ")
eaj_lat = np.array(eaj_lat); eaj_str = np.array(eaj_str)
wpj_lat = np.array(wpj_lat); wpj_str = np.array(wpj_str)

# ============================================================
# 2. Trend analysis
# ============================================================
print("\n=== Trend analysis ===")
for name, vals in [("EAJ latitude", eaj_lat), ("WPJ latitude", wpj_lat),
                    ("EAJ strength", eaj_str), ("WPJ strength", wpj_str)]:
    m_fin = np.isfinite(vals)
    if m_fin.sum() >= 5:
        sl, ic, r, p, se = stats.linregress(years[m_fin], vals[m_fin])
    else:
        sl, r, p = np.nan, np.nan, np.nan
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
    print(f"  {name:15s}: trend={sl:+.3f}/yr  r={r:+.3f}  p={p:.4f} {sig}  "
          f"mean={np.nanmean(vals):.1f}  total_change={sl*len(years):.1f}")

# Running mean to detect regime shift
rm = 11  # 11-year running mean
for name, vals in [("EAJ latitude", eaj_lat), ("WPJ latitude", wpj_lat)]:
    rm_vals = pd.Series(vals).rolling(rm, center=True).mean().values
    # Compare first half vs second half
    mid = len(years) // 2
    h1 = vals[:mid]; h2 = vals[mid:]
    t, p = stats.ttest_ind(h1, h2)
    print(f"\n  {name} regime shift (1982-2002 vs 2003-2024):")
    print(f"    P1 mean={h1.mean():.1f}  P2 mean={h2.mean():.1f}  diff={h2.mean()-h1.mean():+.1f}  t={t:.2f}  p={p:.4f}")

# ============================================================
# 3. Load SST for driver analysis
# ============================================================
print("\n3. Loading SST...", flush=True)
sst_all = []
for y in years:
    ds_list = []
    for mo in [7, 8]:
        f = f"{SST_DIR}/ERA5m_{y}{mo:02d}.nc"
        if os.path.exists(f):
            ds_list.append(roll(xr.open_dataset(f).sst.squeeze().load()))
    sst_all.append(xr.concat(ds_list, dim="time").mean("time").values)
sst_all = np.array(sst_all)
sst_lats = ds_list[0].latitude.values
sst_lons = ds_list[0].longitude.values

# SST box correlations with jet latitude
sst_boxes = {
    "Nino3.4": ((-5, 5), (-170, -120)),
    "NW Pacific": ((25, 40), (120, 160)),
    "Kuroshio": ((30, 40), (140, 170)),
    "Indian Ocean": ((-10, 20), (60, 100)),
    "Arctic": ((65, 85), (0, 180)),
    "N. Atlantic": ((50, 65), (-40, 0)),
    "Tropical WP": ((5, 15), (120, 160)),
    "Subtropical WP": ((15, 25), (120, 160)),
}

print("\n=== SST correlations with jet latitude (raw, with trend) ===")
print(f"{'Box':20s} | {'EAJ lat':>8s}   {'p':>6s} | {'WPJ lat':>8s}   {'p':>6s}")
print("-" * 65)
for name, ((la0, la1), (lo0, lo1)) in sst_boxes.items():
    lm = (sst_lats >= la0) & (sst_lats <= la1)
    lm2 = (sst_lons >= lo0) & (sst_lons <= lo1)
    ts = np.array([np.nanmean(sst_all[k][np.ix_(lm, lm2)]) for k in range(len(years))])
    m = np.isfinite(ts)
    r_eaj, p_eaj = stats.pearsonr(ts[m], eaj_lat[m])
    r_wpj, p_wpj = stats.pearsonr(ts[m], wpj_lat[m])
    se = "*" if p_eaj < 0.05 else " "
    sw = "*" if p_wpj < 0.05 else " "
    print(f"  {name:18s} | {r_eaj:+.3f}{se}  {p_eaj:.4f} | {r_wpj:+.3f}{sw}  {p_wpj:.4f}")

# ============================================================
# 4. PLOT
# ============================================================
print("\n4. Plotting...", flush=True)
fig, axes = plt.subplots(3, 2, figsize=(16, 15))
fig.subplots_adjust(hspace=0.35, wspace=0.30)

# (a) EAJ latitude time series
ax = axes[0, 0]
ax.bar(years, eaj_lat - eaj_lat.mean(), color=np.where(eaj_lat > eaj_lat.mean(), "#B22222", "#1565C0"),
       alpha=0.7, edgecolor="#333", lw=0.5)
rm_eaj = pd.Series(eaj_lat).rolling(11, center=True).mean().values
ax.plot(years, rm_eaj - eaj_lat.mean(), color="#333", lw=2.5, label="11-yr running mean")
sl, ic, r, p, _ = stats.linregress(years, eaj_lat)
ax.plot(years, sl * years + ic - eaj_lat.mean(), color="#B22222", lw=2, ls="--",
        label=f"trend: {sl:+.03f}°/yr (p={p:.3f})")
ax.axhline(0, color="#999", lw=0.8)
ax.set_xlabel("Year"); ax.set_ylabel(f"EAJ latitude anomaly (°N)\n(mean={eaj_lat.mean():.1f}°N)")
ax.set_title("(a) EAJ latitude (80-130°E)", loc="left", fontweight="bold")
ax.legend(fontsize=10, frameon=True); despine(ax)

# (b) WPJ latitude time series
ax = axes[0, 1]
ax.bar(years, wpj_lat - wpj_lat.mean(), color=np.where(wpj_lat > wpj_lat.mean(), "#B22222", "#1565C0"),
       alpha=0.7, edgecolor="#333", lw=0.5)
rm_wpj = pd.Series(wpj_lat).rolling(11, center=True).mean().values
ax.plot(years, rm_wpj - wpj_lat.mean(), color="#333", lw=2.5, label="11-yr running mean")
sl2, ic2, r2, p2, _ = stats.linregress(years, wpj_lat)
ax.plot(years, sl2 * years + ic2 - wpj_lat.mean(), color="#B22222", lw=2, ls="--",
        label=f"trend: {sl2:+.03f}°/yr (p={p2:.3f})")
ax.axhline(0, color="#999", lw=0.8)
ax.set_xlabel("Year"); ax.set_ylabel(f"WPJ latitude anomaly (°N)\n(mean={wpj_lat.mean():.1f}°N)")
ax.set_title("(b) WPJ latitude (130-170°E)", loc="left", fontweight="bold")
ax.legend(fontsize=10, frameon=True); despine(ax)

# (c) EAJ + WPJ latitude together
ax = axes[1, 0]
ax.plot(years, eaj_lat, color="#E07A18", lw=2, label=f"EAJ lat (mean={eaj_lat.mean():.1f}°N)", alpha=0.8)
ax.plot(years, wpj_lat, color="#B22222", lw=2, label=f"WPJ lat (mean={wpj_lat.mean():.1f}°N)", alpha=0.8)
ax.plot(years, rm_eaj, color="#E07A18", lw=3, ls="--")
ax.plot(years, rm_wpj, color="#B22222", lw=3, ls="--")
r_ew, p_ew = stats.pearsonr(eaj_lat, wpj_lat)
ax.text(0.05, 0.95, f"r(EAJ,WPJ lat) = {r_ew:+.2f} (p={p_ew:.4f})",
        transform=ax.transAxes, va="top", fontsize=12, fontweight="bold")
ax.set_xlabel("Year"); ax.set_ylabel("Jet latitude (°N)")
ax.set_title("(c) EAJ vs WPJ latitude comparison", loc="left", fontweight="bold")
ax.legend(fontsize=10, frameon=True); despine(ax)

# (d) Jet strength time series
ax = axes[1, 1]
ax.plot(years, eaj_str, color="#E07A18", lw=2, label="EAJ strength", alpha=0.8)
ax.plot(years, wpj_str, color="#B22222", lw=2, label="WPJ strength", alpha=0.8)
m_es = np.isfinite(eaj_str); m_ws = np.isfinite(wpj_str)
sl_es, _, _, p_es, _ = stats.linregress(years[m_es], eaj_str[m_es]) if m_es.sum()>=5 else (np.nan,0,0,np.nan,0)
sl_ws, _, _, p_ws, _ = stats.linregress(years[m_ws], wpj_str[m_ws]) if m_ws.sum()>=5 else (np.nan,0,0,np.nan,0)
ax.text(0.05, 0.95, f"EAJ str trend: {sl_es:+.03f} m/s/yr (p={p_es:.3f})\n"
        f"WPJ str trend: {sl_ws:+.03f} m/s/yr (p={p_ws:.3f})",
        transform=ax.transAxes, va="top", fontsize=11, fontweight="bold")
ax.set_xlabel("Year"); ax.set_ylabel("U200 mean (m/s)")
ax.set_title("(d) EAJ/WPJ strength trend", loc="left", fontweight="bold")
ax.legend(fontsize=10, frameon=True); despine(ax)

# (e) WPJ latitude vs key SST boxes
ax = axes[2, 0]
key_sst = ["NW Pacific", "Kuroshio", "Arctic", "Subtropical WP"]
colors_sst = ["#B22222", "#2E7D32", "#1565C0", "#E07A18"]
for name, col in zip(key_sst, colors_sst):
    (la0, la1), (lo0, lo1) = sst_boxes[name]
    lm = (sst_lats >= la0) & (sst_lats <= la1)
    lm2 = (sst_lons >= lo0) & (sst_lons <= lo1)
    ts = np.array([np.nanmean(sst_all[k][np.ix_(lm, lm2)]) for k in range(len(years))])
    # Standardize
    ts_z = (ts - ts.mean()) / ts.std()
    r, p = stats.pearsonr(ts, wpj_lat)
    sig = "*" if p < 0.05 else ""
    ax.plot(years, ts_z, color=col, lw=1.5, alpha=0.7, label=f"{name} (r={r:+.2f}{sig})")
# Add WPJ lat standardized
wpj_z = (wpj_lat - wpj_lat.mean()) / wpj_lat.std()
ax.plot(years, wpj_z, color="#333", lw=2.5, label="WPJ latitude")
ax.axhline(0, color="#999", lw=0.8)
ax.set_xlabel("Year"); ax.set_ylabel("Standardized anomaly")
ax.set_title("(e) WPJ latitude vs SST drivers", loc="left", fontweight="bold")
ax.legend(fontsize=8.5, frameon=True, ncol=2); despine(ax)

# (f) Epoch comparison: P1 vs P2
ax = axes[2, 1]
mid = len(years) // 2
p1_years = years[:mid]; p2_years = years[mid:]
metrics = {
    "EAJ lat": (np.nanmean(eaj_lat[:mid]), np.nanmean(eaj_lat[mid:])),
    "WPJ lat": (np.nanmean(wpj_lat[:mid]), np.nanmean(wpj_lat[mid:])),
    "EAJ str": (np.nanmean(eaj_str[:mid]), np.nanmean(eaj_str[mid:])),
    "WPJ str": (np.nanmean(wpj_str[:mid]), np.nanmean(wpj_str[mid:])),
}
x = np.arange(len(metrics))
w = 0.35
p1_vals = [v[0] if np.isfinite(v[0]) else 0 for v in metrics.values()]
p2_vals = [v[1] if np.isfinite(v[1]) else 0 for v in metrics.values()]
ax.bar(x - w / 2, p1_vals, w, color="#1565C0", alpha=0.7,
       label=f"P1 ({p1_years[0]}-{p1_years[-1]})", edgecolor="#333", lw=0.8)
ax.bar(x + w / 2, p2_vals, w, color="#B22222", alpha=0.7,
       label=f"P2 ({p2_years[0]}-{p2_years[-1]})", edgecolor="#333", lw=0.8)
for i, (k, (v1, v2)) in enumerate(metrics.items()):
    diff = v2 - v1
    all_vars = [eaj_lat, wpj_lat, eaj_str, wpj_str]
    v = all_vars[i]
    m1 = np.isfinite(v[:mid]); m2 = np.isfinite(v[mid:])
    if m1.sum() > 2 and m2.sum() > 2:
        t, p = stats.ttest_ind(v[:mid][m1], v[mid:][m2])
    else:
        t, p = np.nan, np.nan
    sig = "*" if p < 0.05 else ""
    ax.text(i, max(v1, v2) + 0.3, f"{diff:+.1f}{sig}", ha="center", fontsize=10, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(list(metrics.keys()), fontsize=11)
ax.set_title("(f) Epoch comparison: P1 vs P2", loc="left", fontweight="bold")
ax.legend(fontsize=10, frameon=True); despine(ax)

fig.suptitle("EAJ and WPJ northward trend: time series, drivers, and regime shift",
             fontsize=16, fontweight="bold")

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/analysis_jet_northward_trend.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    print(f"Saved: analysis_jet_northward_trend.{ext}")
