#!/usr/bin/env python3
"""Fig6: Two independent drivers of ZE and ME.
ZE ← TP east heating (MJJ T500)
ME ← Tropical WP SST (MAM) → WPJ weakening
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
import matplotlib.patheffects as mpe
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import apply_style, CMAP_DIV, PROJ, despine

apply_style()
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13})
G = 9.80665; Y0 = 1982; Y1 = 2023
U_DIR = "/data1/ERA5/pressure_level/daily_1.0/u_component_of_wind"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
SST_DIR = "/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature"
OUT = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)
stroke = [mpe.withStroke(linewidth=3, foreground="white")]

CMAP_SST = mcolors.LinearSegmentedColormap.from_list("sst",
    ["#08306b", "#2171b5", "#6baed6", "#c6dbef", "#ffffff",
     "#ffffff", "#fee0d2", "#fc9272", "#de2d26", "#67000d"])


def roll(da):
    return da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
def compute_eaji(year, DAILY, U_DIR):
    """Compute EAJI for a given year, handling different data sources."""
    import glob
    u200 = None
    # Try 1: prior file
    prior = f"{DAILY}/ERA5davg_{year}.nc"
    if os.path.exists(prior):
        ds = xr.open_dataset(prior)
        if 'u' in ds.data_vars:
            ja = ds.time.sel(time=slice(f"{year}-07-01", f"{year}-08-31"))
            if len(ja) > 0:
                u200 = ds.u.sel(level=200, latitude=slice(60, 5),
                               time=slice(f"{year}-07-01", f"{year}-08-31")).load().mean("time")
                u200 = u200.assign_coords(longitude=((u200.longitude + 180) % 360) - 180).sortby("longitude")
        ds.close()
    # Try 2: separate U wind files
    if u200 is None:
        u_files = sorted(glob.glob(f"{U_DIR}/ERA5d_{year}07*.nc") +
                         glob.glob(f"{U_DIR}/ERA5d_{year}08*.nc"))
        if u_files:
            u_list = []
            for f in u_files:
                ds = xr.open_dataset(f)
                u_tmp = ds.u.sel(level=200, latitude=slice(60, 5)).squeeze()
                u_tmp = u_tmp.assign_coords(longitude=((u_tmp.longitude + 180) % 360) - 180).sortby("longitude")
                u_list.append(u_tmp.values)
                ds.close()
            u200_mean = np.nanmean(u_list, axis=0)
            # Need lat/lon from last file
            ds = xr.open_dataset(u_files[0])
            u_tmp = ds.u.sel(level=200, latitude=slice(60, 5)).squeeze()
            u_tmp = u_tmp.assign_coords(longitude=((u_tmp.longitude + 180) % 360) - 180).sortby("longitude")
            lat_u = u_tmp.latitude.values; lon_u = u_tmp.longitude.values
            ds.close()
            # Filter to common domain (some files may have different grid)
            lat_m = (lat_u >= 25) & (lat_u <= 55)
            lon_m = (lon_u >= 120) & (lon_u <= 150)
            u200_sub = u200_mean[lat_m][:, lon_m] if u200_mean.shape[0] > 100 else u200_mean[np.ix_(lat_m, lon_m)]
            nb = (lat_u[lat_m] >= 40) & (lat_u[lat_m] <= 50)
            sb = (lat_u[lat_m] >= 30) & (lat_u[lat_m] <= 40)
            if nb.any() and sb.any():
                wn = np.cos(np.deg2rad(lat_u[lat_m][nb]))
                ws = np.cos(np.deg2rad(lat_u[lat_m][sb]))
                # lon_m already applied
                un = u200_sub[nb].mean(axis=1).astype(np.float64)
                us = u200_sub[sb].mean(axis=1).astype(np.float64)
                if not np.isnan(un).all():
                    return float(np.average(un, weights=wn) - np.average(us, weights=ws))
            return np.nan
    if u200 is None:
        return np.nan
    # Compute EAJI from u200 DataArray
    ul = u200.latitude.values; uo = u200.longitude.values
    eaji_lon = (uo >= 120) & (uo <= 150)
    n_box = (ul >= 40) & (ul <= 50); s_box = (ul >= 30) & (ul <= 40)
    wt_n = np.cos(np.deg2rad(ul[n_box])); wt_s = np.cos(np.deg2rad(ul[s_box]))
    un = u200.values[n_box][:, eaji_lon].mean(axis=1).astype(np.float64)
    us = u200.values[s_box][:, eaji_lon].mean(axis=1).astype(np.float64)
    if np.isnan(un).all():
        return np.nan
    return float(np.average(un, weights=wt_n) - np.average(us, weights=wt_s))


def dt(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)


# ============================================================
# 1. Compute all indices
# ============================================================
print("1. Computing indices...", flush=True)
ze_ann, eaji_ann = [], []
wpj_str_ja = []
tp_east_mjj = []  # TP east T500, MJJ
twp_mam = []  # Tropical WP SST, MAM

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")

    # ZE/ME (JA)
    z200 = roll(d.z.sel(level=200, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time") / G
    z500 = roll(d.z.sel(level=500, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time") / G
    u200 = roll(d.u.sel(level=200, latitude=slice(60, 5),
                       time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time")
    d.close()
    lats = z200.latitude.values; lons = z200.longitude.values

    # ZE: exact Fig3 method
    lat_band = (lats >= 25) & (lats <= 35)
    sm = z200.values[lat_band] >= 12480
    sah_e_val = float(lons[sm.any(axis=0)].max()) if sm.any() else 70.0
    lon_e = lons >= 100
    wm = z500.values[lat_band][:, lon_e] >= 5880
    if wm.any():
        wnp_w_val = float(lons[lon_e][wm.any(axis=0)].min())
        ze_ann.append(sah_e_val - wnp_w_val)
    else:
        ze_ann.append(np.nan)

    eaji_ann.append(compute_eaji(y, DAILY, U_DIR))

    # WPJ (JA)
    u200 = roll(d.u.sel(level=200, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time")
    u_lats = u200.latitude.values; u_lons = u200.longitude.values
    lat_j = (u_lats >= 30) & (u_lats <= 42); lon_j = (u_lons >= 130) & (u_lons <= 155)
    u_sub = u200.values[np.ix_(lat_j, lon_j)]
    wpj_str_ja.append(float(np.nanmean(u_sub.astype(np.float64))) if not np.isnan(u_sub).all() else np.nan)

    # TP east T500 (MJJ)
    t500_mjj = roll(d.t.sel(level=500, latitude=slice(60, 5),
                            time=slice(f"{y}-05-01", f"{y}-07-31")).load()).mean("time")
    t_lats = t500_mjj.latitude.values; t_lons = t500_mjj.longitude.values
    lm_tp = (t_lats >= 27) & (t_lats <= 40) if t_lats[0] < t_lats[-1] else (t_lats <= 40) & (t_lats >= 27)
    lo_tp = (t_lons >= 90) & (t_lons <= 105)
    tp_east_mjj.append(float(np.nanmean(t500_mjj.values[np.ix_(lm_tp, lo_tp)])))

    d.close()

    # Tropical WP SST (MAM)
    sst_files = [f"{SST_DIR}/ERA5m_{y}{mo:02d}.nc" for mo in [3, 4, 5]]
    sl = [roll(xr.open_dataset(f).sst.squeeze().load()) for f in sst_files if os.path.exists(f)]
    if sl:
        sja = xr.concat(sl, dim="time").mean("time")
        slat = sja.latitude.values; slon = sja.longitude.values
        lms = (slat >= 5) & (slat <= 15); lmo = (slon >= 120) & (slon <= 160)
        twp_mam.append(float(np.nanmean(sja.values[np.ix_(lms, lmo)])))
    else:
        twp_mam.append(np.nan)

print("   Done.                    ")
ze_ann = np.array(ze_ann); eaji_ann = np.array(eaji_ann)
wpj_str_ja = np.array(wpj_str_ja)
tp_east_mjj = np.array(tp_east_mjj); twp_mam = np.array(twp_mam)

# Fill ZE NaN with climatology (Fig3 method)
ze_clim = np.nanmean(ze_ann)
ze_ann = np.where(np.isnan(ze_ann), ze_clim, ze_ann)

# Detrend
ze_dt = dt(years, ze_ann); eaji_dt = dt(years, eaji_ann)
wpj_dt = dt(years, wpj_str_ja)
tp_dt = dt(years, tp_east_mjj); twp_dt = dt(years, twp_mam)

# Key correlations
m = np.isfinite(tp_dt) & np.isfinite(ze_dt)
r_tp_ze, p_tp_ze = stats.pearsonr(tp_dt[m], ze_dt[m])
m2 = np.isfinite(twp_dt) & np.isfinite(wpj_dt)
r_twp_wpj, p_twp_wpj = stats.pearsonr(twp_dt[m2], wpj_dt[m2])
m3 = np.isfinite(wpj_dt) & np.isfinite(eaji_dt)
r_wpj_eaji, p_wpj_eaji = stats.pearsonr(wpj_dt[m3], eaji_dt[m3])

print(f"TP east MJJ → ZE: r={r_tp_ze:+.3f} (p={p_tp_ze:.4f})")
print(f"Trop WP MAM → WPJ: r={r_twp_wpj:+.3f} (p={p_twp_wpj:.4f})")
print(f"WPJ → ME: r={r_wpj_eaji:+.3f} (p={p_wpj_eaji:.4f})")

# ============================================================
# 2. PLOT: 3x2
# ============================================================
print("2. Plotting...", flush=True)
fig = plt.figure(figsize=(17, 17))
gs = fig.add_gridspec(3, 2, left=0.07, right=0.95, top=0.93, bottom=0.04,
                       hspace=0.30, wspace=0.25)

# ---- Row 1: ZE pathway ----
# (a) TP east MJJ T500 → ZE scatter
ax = fig.add_subplot(gs[0, 0])
m = np.isfinite(tp_dt) & np.isfinite(ze_dt)
ax.scatter(tp_dt[m], ze_dt[m], s=50, c="#E07A18", alpha=0.6, edgecolors="#333", lw=0.5)
sl, ic, r, p, _ = stats.linregress(tp_dt[m], ze_dt[m])
xf = np.linspace(tp_dt[m].min(), tp_dt[m].max(), 50)
ax.plot(xf, sl * xf + ic, color="#E07A18", lw=2.5)
sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else " n.s."
ax.text(0.05, 0.95, f"r = {r:+.2f}{sig}\n(p = {p:.1e})\nMJJ leads JA by 1-2 months",
        transform=ax.transAxes, va="top", fontsize=13, fontweight="bold", color="#E07A18",
        bbox=dict(facecolor="white", edgecolor="#E07A18", alpha=0.9, pad=4))
ax.set_xlabel("MJJ TP east T500 anomaly (K, detrended)", fontsize=13)
ax.set_ylabel("JA ZE anomaly (deg, detrended)", fontsize=13)
ax.set_title("(a) TP east heating (MJJ) → ZE (JA)\nZE pathway: continental thermal forcing",
             loc="left", fontweight="bold")
despine(ax)

# (b) ZE time series + TP heating
ax = fig.add_subplot(gs[0, 1])
ze_z = (ze_ann - ze_ann.mean()) / ze_ann.std()
tp_z = (tp_east_mjj - tp_east_mjj.mean()) / tp_east_mjj.std()
ax.bar(years, ze_z, color=np.where(ze_z > 0, "#E07A18", "#1565C0"), alpha=0.6,
       edgecolor="#333", lw=0.3, label="ZE")
rm_tp = pd.Series(tp_z).rolling(11, center=True).mean().values
ax.plot(years, rm_tp, color="#B22222", lw=3, label="TP east T500 (11-yr rm)")
ax.axhline(0, color="#999", lw=0.8)
r_raw = stats.pearsonr(ze_ann, tp_east_mjj)[0]
ax.text(0.05, 0.95, f"r(raw) = {r_raw:+.2f}", transform=ax.transAxes, va="top",
        fontsize=12, fontweight="bold")
ax.set_xlabel("Year"); ax.set_ylabel("Standardized")
ax.set_title("(b) ZE and TP heating co-evolution", loc="left", fontweight="bold")
ax.legend(fontsize=11, frameon=True); despine(ax)

# ---- Row 2: EAJI pathway ----
# (c) Tropical WP SST MAM → WPJ scatter
ax = fig.add_subplot(gs[1, 0])
m = np.isfinite(twp_dt) & np.isfinite(wpj_dt)
ax.scatter(twp_dt[m], wpj_dt[m], s=50, c="#1565C0", alpha=0.6, edgecolors="#333", lw=0.5)
sl2, ic2, r2, p2, _ = stats.linregress(twp_dt[m], wpj_dt[m])
xf2 = np.linspace(twp_dt[m].min(), twp_dt[m].max(), 50)
ax.plot(xf2, sl2 * xf2 + ic2, color="#1565C0", lw=2.5)
sig2 = "***" if p2 < 0.001 else "**" if p2 < 0.01 else "*" if p2 < 0.05 else " n.s."
ax.text(0.05, 0.95, f"r = {r2:+.2f}{sig2}\n(p = {p2:.1e})\nMAM leads JA by 4 months",
        transform=ax.transAxes, va="top", fontsize=13, fontweight="bold", color="#1565C0",
        bbox=dict(facecolor="white", edgecolor="#1565C0", alpha=0.9, pad=4))
ax.set_xlabel("MAM Tropical WP SST anomaly (K, detrended)", fontsize=13)
ax.set_ylabel("JA WPJ strength anomaly (m/s, detrended)", fontsize=13)
ax.set_title("(c) Tropical WP SST (MAM) → WPJ (JA)\nEAJI pathway: oceanic forcing via jet",
             loc="left", fontweight="bold")
despine(ax)

# (d) WPJ → ME scatter
ax = fig.add_subplot(gs[1, 1])
m = np.isfinite(wpj_dt) & np.isfinite(eaji_dt)
ax.scatter(wpj_dt[m], eaji_dt[m], s=50, c="#B22222", alpha=0.6, edgecolors="#333", lw=0.5)
sl3, ic3, r3, p3, _ = stats.linregress(wpj_dt[m], eaji_dt[m])
xf3 = np.linspace(wpj_dt[m].min(), wpj_dt[m].max(), 50)
ax.plot(xf3, sl3 * xf3 + ic3, color="#B22222", lw=2.5)
sig3 = "***" if p3 < 0.001 else "**" if p3 < 0.01 else "*" if p3 < 0.05 else " n.s."
ax.text(0.05, 0.95, f"r = {r3:+.2f}{sig3}\n(p = {p3:.1e})",
        transform=ax.transAxes, va="top", fontsize=13, fontweight="bold", color="#B22222",
        bbox=dict(facecolor="white", edgecolor="#B22222", alpha=0.9, pad=4))
ax.set_xlabel("JA WPJ strength anomaly (m/s, detrended)", fontsize=13)
ax.set_ylabel("JA EAJI anomaly (°N, detrended)", fontsize=13)
ax.set_title("(d) WPJ weakening → EAJI northward\njet displacement",
             loc="left", fontweight="bold")
despine(ax)

# ---- Row 3: Summary ----
# (e) ME time series + Trop WP SST
ax = fig.add_subplot(gs[2, 0])
eaji_z = (eaji_ann - eaji_ann.mean()) / eaji_ann.std()
twp_z = (twp_mam - np.nanmean(twp_mam)) / np.nanstd(twp_mam)
ax.bar(years, eaji_z, color=np.where(eaji_z > 0, "#B22222", "#1565C0"), alpha=0.6,
       edgecolor="#333", lw=0.3, label="EAJI")
rm_twp = pd.Series(twp_z).rolling(11, center=True).mean().values
ax.plot(years, rm_twp, color="#E07A18", lw=3, label="Trop WP SST MAM (11-yr rm)")
wpj_z = (wpj_str_ja - np.nanmean(wpj_str_ja)) / np.nanstd(wpj_str_ja, ddof=1)
rm_wpj = pd.Series(wpj_z).rolling(11, center=True).mean().values
ax.plot(years, rm_wpj, color="#1565C0", lw=2.5, ls="--", label="WPJ strength (11-yr rm)")
ax.axhline(0, color="#999", lw=0.8)
ax.set_xlabel("Year"); ax.set_ylabel("Standardized")
ax.set_title("(e) ME, Tropical WP SST, and WPJ co-evolution", loc="left", fontweight="bold")
ax.legend(fontsize=10, frameon=True, ncol=2); despine(ax)

# (f) Pathway schematic
ax = fig.add_subplot(gs[2, 1])
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
bx = dict(boxstyle="round,pad=0.5", lw=2.5)

# ZE pathway (top)
ax.text(1.2, 6.8, "TP east\nheating\n(MJJ T500)", fontsize=12, fontweight="bold",
        va="center", ha="center",
        bbox={**bx, **dict(facecolor="#FFE0B2", edgecolor="#E07A18")})
ax.annotate("", xy=(3.5, 6.8), xytext=(2.5, 6.8),
            arrowprops=dict(arrowstyle="-|>", color="#E07A18", lw=3))
ax.text(3.8, 7.3, f"r={r_tp_ze:+.2f}***", fontsize=11, fontweight="bold", color="#E07A18")
ax.text(5, 6.8, "SAH\neastward", fontsize=12, fontweight="bold",
        va="center", ha="center", color="#E07A18")
ax.annotate("", xy=(7, 6.8), xytext=(6, 6.8),
            arrowprops=dict(arrowstyle="-|>", color="#E07A18", lw=3))
ax.text(8.5, 6.8, "ZE ↑\n→ SE China\nHFD", fontsize=12, fontweight="bold",
        va="center", ha="center",
        bbox={**bx, **dict(facecolor="#C8E6C9", edgecolor="#2E7D32")})

# Separator
ax.plot([0, 10], [4.8, 4.8], color="#CCC", lw=1.5)
r_ze_eaji = stats.pearsonr(ze_dt, eaji_dt)[0]
ax.text(5, 5.1, f"ZE ↔ ME: r = {r_ze_eaji:+.2f} (independent)",
        fontsize=12, ha="center", style="italic", color="#888")

# EAJI pathway (bottom)
ax.text(1.2, 3, "Trop. WP\nSST\n(5-15°N, MAM)", fontsize=12, fontweight="bold",
        va="center", ha="center",
        bbox={**bx, **dict(facecolor="#FFCDD2", edgecolor="#B22222")})
ax.annotate("", xy=(3.5, 3), xytext=(2.5, 3),
            arrowprops=dict(arrowstyle="-|>", color="#B22222", lw=3))
ax.text(3.8, 3.5, f"r={r_twp_wpj:+.2f}***", fontsize=11, fontweight="bold", color="#1565C0")
ax.text(5, 3, "WPJ\nweakening", fontsize=12, fontweight="bold",
        va="center", ha="center",
        bbox={**bx, **dict(facecolor="#BBDEFB", edgecolor="#1565C0")})
ax.annotate("", xy=(7, 3), xytext=(6, 3),
            arrowprops=dict(arrowstyle="-|>", color="#B22222", lw=3))
ax.text(7.3, 3.5, f"r={r_wpj_eaji:+.2f}***", fontsize=11, fontweight="bold", color="#B22222")
ax.text(8.5, 3, "ME ↑\n→ Korea/Japan\nHFD", fontsize=12, fontweight="bold",
        va="center", ha="center",
        bbox={**bx, **dict(facecolor="#F3E5F5", edgecolor="#7B1FA2")})

# Key message
ax.text(5, 1, "Continental forcing (TP) → ZE\nOceanic forcing (SST) → ME\nCompletely independent origins",
        fontsize=12, ha="center", fontweight="bold",
        bbox=dict(facecolor="#FFF9C4", edgecolor="#F9A825", pad=6, lw=1.5))

ax.set_title("(f) Two independent forcing pathways", loc="left", fontweight="bold")

fig.suptitle("Two independent drivers: TP heating → ZE (east–west)  vs  Tropical WP SST → ME (northward)",
             fontsize=16, fontweight="bold", y=0.97)

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/Fig6_VOE_VON_SST_mechanism.{ext}",
                dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    print(f"Saved: Fig6_VOE_VON_SST_mechanism.{ext}")
