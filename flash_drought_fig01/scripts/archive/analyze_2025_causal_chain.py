#!/usr/bin/env python3
"""2025 Gangneung flash drought causal chain:
NWP SST warming → Jet northward → WNPSH northward → Korea high pressure → HFD
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys, glob, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np, pandas as pd, xarray as xr
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as mpe
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import apply_style, CMAP_DIV, PROJ, despine

apply_style()
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14})
G = 9.80665
Y0, Y1 = 1982, 2024
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
U_DIR = "/data1/ERA5/pressure_level/daily_1.0/u_component_of_wind"
Z_DIR = "/data1/ERA5/pressure_level/daily_1.0/geopotential"
SST_DIR = "/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature"
SM_FILE = BASE + "/003.Heatwave_Prcp/000.data/00.KMA_base/JULES/JULES_ERA5_VARS_pentad_19802025.nc"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)
GLAT, GLON = 37.75, 128.9  # Gangneung
EVENT = ("2025-08-19", "2025-09-08")


def roll(da):
    return da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")


# ============================================================
# 1. Historical jet + SST + WNPSH for reference
# ============================================================
print("1. Computing historical metrics...", flush=True)
eaj_lat_h, wpj_lat_h, wpj_str_h = [], [], []
wnpsh_n_h = []
nwp_sst_h = []

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    u200 = roll(d.u.sel(level=200, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time")
    z850 = roll(d.z.sel(level=850, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time") / G
    d.close()
    u_lats = u200.latitude.values; u_lons = u200.longitude.values

    for lr, ll in [((80, 130), eaj_lat_h), ((130, 170), wpj_lat_h)]:
        lj = (u_lons >= lr[0]) & (u_lons <= lr[1])
        la = (u_lats >= 25) & (u_lats <= 55)
        us = u200.values[np.ix_(la, lj)].mean(axis=1)
        ll.append(float(u_lats[la][np.argmax(us)]))

    # WPJ strength
    lj = (u_lons >= 130) & (u_lons <= 170); la = (u_lats >= 25) & (u_lats <= 55)
    wpj_str_h.append(float(np.nanmean(u200.values[np.ix_(la, lj)].astype(np.float64))))

    # WNPSH north Z850
    lats_z = z850.latitude.values; lons_z = z850.longitude.values
    lm = (lons_z >= 115) & (lons_z <= 145)
    rows = (z850.values[:, lm] >= 1510).any(axis=1)
    idx = np.where(rows)[0]
    wnpsh_n_h.append(float(lats_z[idx[0]]) if len(idx) > 0 else np.nan)

    # NWP SST
    sst_files = [f"{SST_DIR}/ERA5m_{y}{m:02d}.nc" for m in [7, 8]]
    sst_list = [roll(xr.open_dataset(f).sst.squeeze().load()) for f in sst_files if os.path.exists(f)]
    if sst_list:
        sst_ja = xr.concat(sst_list, dim="time").mean("time")
        sl = sst_ja.latitude.values; so = sst_ja.longitude.values
        lm_s = (sl >= 25) & (sl <= 40); lm_o = (so >= 120) & (so <= 160)
        nwp_sst_h.append(float(np.nanmean(sst_ja.values[np.ix_(lm_s, lm_o)])))
    else:
        nwp_sst_h.append(np.nan)

print("   Done.                    ")
eaj_lat_h = np.array(eaj_lat_h); wpj_lat_h = np.array(wpj_lat_h)
wpj_str_h = np.array(wpj_str_h); wnpsh_n_h = np.array(wnpsh_n_h)
nwp_sst_h = np.array(nwp_sst_h)

# ============================================================
# 2. 2025 JA metrics
# ============================================================
print("2. Computing 2025 metrics...", flush=True)

# U200 from dedicated files
files_u = sorted(glob.glob(f"{U_DIR}/ERA5d_202507*.nc") + glob.glob(f"{U_DIR}/ERA5d_202508*.nc"))
u200_list = []
for f in files_u:
    d = xr.open_dataset(f)
    u200_list.append(roll(d.u.sel(level=200, latitude=slice(60, 5))).squeeze().values)
    d.close()
u200_2025 = np.nanmean(u200_list, axis=0)
u_lats_25 = roll(xr.open_dataset(files_u[0]).u.sel(level=200, latitude=slice(60, 5))).squeeze().latitude.values
u_lons_25 = roll(xr.open_dataset(files_u[0]).u.sel(level=200, latitude=slice(60, 5))).squeeze().longitude.values

# EAJ/WPJ 2025
metrics_2025 = {}
for name, lr in [("EAJ", (80, 130)), ("WPJ", (130, 170))]:
    lj = (u_lons_25 >= lr[0]) & (u_lons_25 <= lr[1])
    la = (u_lats_25 >= 25) & (u_lats_25 <= 55)
    us = u200_2025[np.ix_(la, lj)].mean(axis=1)
    metrics_2025[f"{name}_lat"] = float(u_lats_25[la][np.argmax(us)])
    metrics_2025[f"{name}_str"] = float(np.nanmean(u200_2025[np.ix_(la, lj)]))

# Z850 WNPSH 2025
files_z = sorted(glob.glob(f"{Z_DIR}/ERA5d_202507*.nc") + glob.glob(f"{Z_DIR}/ERA5d_202508*.nc"))
z850_list = []
for f in files_z:
    d = xr.open_dataset(f)
    z850_list.append(roll(d.z.sel(level=850, latitude=slice(60, 5))).squeeze().values / G)
    d.close()
z850_2025 = np.nanmean(z850_list, axis=0)
z_lats = roll(xr.open_dataset(files_z[0]).z.sel(level=850, latitude=slice(60, 5))).squeeze().latitude.values
z_lons = roll(xr.open_dataset(files_z[0]).z.sel(level=850, latitude=slice(60, 5))).squeeze().longitude.values

lm = (z_lons >= 115) & (z_lons <= 145)
rows = (z850_2025[:, lm] >= 1510).any(axis=1)
idx = np.where(rows)[0]
metrics_2025["WNPSH_N"] = float(z_lats[idx[0]]) if len(idx) > 0 else np.nan

# NWP SST 2025
sst_2025_files = [f"{SST_DIR}/ERA5m_2025{m:02d}.nc" for m in [7, 8]]
sst_25 = []
for f in sst_2025_files:
    if os.path.exists(f):
        sst_25.append(roll(xr.open_dataset(f).sst.squeeze().load()))
if sst_25:
    sst_ja_25 = xr.concat(sst_25, dim="time").mean("time")
    sl = sst_ja_25.latitude.values; so = sst_ja_25.longitude.values
    lm_s = (sl >= 25) & (sl <= 40); lm_o = (so >= 120) & (so <= 160)
    metrics_2025["NWP_SST"] = float(np.nanmean(sst_ja_25.values[np.ix_(lm_s, lm_o)]))
else:
    metrics_2025["NWP_SST"] = np.nan

# SM at Gangneung
ds_sm = xr.open_dataset(SM_FILE)
rz = (ds_sm.smcl1 + ds_sm.smcl2 + ds_sm.smcl3)
gi = np.argmin(abs(rz.lat.values - GLAT))
gj = np.argmin(abs(rz.lon.values - GLON))
sm_pt = rz.isel(lat=gi, lon=gj).load()
tt = pd.to_datetime(sm_pt.time.values)
# 2025 event period SM
event_mask = (tt >= pd.Timestamp(EVENT[0])) & (tt <= pd.Timestamp(EVENT[1]))
sm_event = sm_pt.values[event_mask]
# Historical same-period SM
md = np.array([t.strftime("%m-%d") for t in tt])
event_md = md[event_mask]
sm_hist_event = []
for y in years:
    yr_mask = (tt.year == y)
    vals = []
    for emd in np.unique(event_md):
        m2 = yr_mask & (md == emd)
        if m2.any():
            vals.append(sm_pt.values[m2][0])
    if vals:
        sm_hist_event.append(np.mean(vals))
sm_hist_event = np.array(sm_hist_event)
metrics_2025["SM_Gangneung"] = float(np.mean(sm_event))
sm_pct = stats.percentileofscore(sm_hist_event, metrics_2025["SM_Gangneung"])
ds_sm.close()

# Print all metrics
print("\n=== 2025 Case Study: Gangneung Flash Drought ===")
print(f"Event period: {EVENT[0]} to {EVENT[1]}")
for k, v in metrics_2025.items():
    if k == "NWP_SST":
        pct = stats.percentileofscore(nwp_sst_h[np.isfinite(nwp_sst_h)], v) if np.isfinite(v) else np.nan
        print(f"  {k}: {v:.2f}°C ({pct:.0f}th pct, clim={np.nanmean(nwp_sst_h):.2f})")
    elif k == "EAJ_lat":
        pct = stats.percentileofscore(eaj_lat_h, v)
        print(f"  {k}: {v:.1f}°N ({pct:.0f}th pct, clim={eaj_lat_h.mean():.1f})")
    elif k == "WPJ_lat":
        pct = stats.percentileofscore(wpj_lat_h, v)
        print(f"  {k}: {v:.1f}°N ({pct:.0f}th pct, clim={wpj_lat_h.mean():.1f})")
    elif k == "WPJ_str":
        pct = stats.percentileofscore(wpj_str_h[np.isfinite(wpj_str_h)], v)
        print(f"  {k}: {v:.1f} m/s ({pct:.0f}th pct, clim={np.nanmean(wpj_str_h):.1f})")
    elif k == "WNPSH_N":
        pct = stats.percentileofscore(wnpsh_n_h[np.isfinite(wnpsh_n_h)], v) if np.isfinite(v) else np.nan
        print(f"  {k}: {v:.1f}°N ({pct:.0f}th pct, clim={np.nanmean(wnpsh_n_h):.1f})")
    elif k == "SM_Gangneung":
        print(f"  {k}: {v:.1f} kg/m2 ({sm_pct:.0f}th pct)")

# ============================================================
# 3. PLOT: causal chain
# ============================================================
print("\n3. Plotting...", flush=True)
fig = plt.figure(figsize=(18, 14))
gs = fig.add_gridspec(2, 3, left=0.06, right=0.96, top=0.90, bottom=0.06,
                       hspace=0.32, wspace=0.28)

stroke = [mpe.withStroke(linewidth=3, foreground="white")]

# (a) NWP SST time series + 2025
ax = fig.add_subplot(gs[0, 0])
ax.bar(years, nwp_sst_h - np.nanmean(nwp_sst_h),
       color=np.where(nwp_sst_h > np.nanmean(nwp_sst_h), "#B22222", "#1565C0"),
       alpha=0.7, edgecolor="#333", lw=0.5)
if np.isfinite(metrics_2025["NWP_SST"]):
    ax.bar(2025, metrics_2025["NWP_SST"] - np.nanmean(nwp_sst_h), color="#FF0000",
           edgecolor="#333", lw=1.5, zorder=5)
    ax.text(2025, metrics_2025["NWP_SST"] - np.nanmean(nwp_sst_h) + 0.05,
            "2025", ha="center", fontsize=10, fontweight="bold", color="#FF0000")
sl, ic, r, p, _ = stats.linregress(years[np.isfinite(nwp_sst_h)], nwp_sst_h[np.isfinite(nwp_sst_h)])
ax.plot(years, sl * years + ic - np.nanmean(nwp_sst_h), color="#B22222", lw=2, ls="--")
ax.axhline(0, color="#999", lw=0.8)
pct_sst = stats.percentileofscore(nwp_sst_h[np.isfinite(nwp_sst_h)], metrics_2025["NWP_SST"]) if np.isfinite(metrics_2025["NWP_SST"]) else np.nan
ax.set_title(f"(a) NWP SST (25-40°N, 120-160°E)\n2025: {pct_sst:.0f}th pct", loc="left", fontweight="bold")
ax.set_xlabel("Year"); ax.set_ylabel("SST anomaly (°C)")
despine(ax)

# (b) WPJ latitude time series + 2025
ax = fig.add_subplot(gs[0, 1])
ax.bar(years, wpj_lat_h - wpj_lat_h.mean(),
       color=np.where(wpj_lat_h > wpj_lat_h.mean(), "#B22222", "#1565C0"),
       alpha=0.7, edgecolor="#333", lw=0.5)
ax.bar(2025, metrics_2025["WPJ_lat"] - wpj_lat_h.mean(), color="#FF0000",
       edgecolor="#333", lw=1.5, zorder=5)
ax.text(2025, metrics_2025["WPJ_lat"] - wpj_lat_h.mean() + 0.3,
        "2025", ha="center", fontsize=10, fontweight="bold", color="#FF0000")
rm = pd.Series(list(wpj_lat_h) + [metrics_2025["WPJ_lat"]]).rolling(11, center=True).mean().values
ax.plot(list(years) + [2025], rm, color="#333", lw=2.5)
ax.axhline(0, color="#999", lw=0.8)
pct_wl = stats.percentileofscore(wpj_lat_h, metrics_2025["WPJ_lat"])
ax.set_title(f"(b) WPJ latitude (130-170°E)\n2025: {metrics_2025['WPJ_lat']:.0f}°N ({pct_wl:.0f}th pct)",
             loc="left", fontweight="bold")
ax.set_xlabel("Year"); ax.set_ylabel(f"WPJ lat anomaly (°N)")
despine(ax)

# (c) WNPSH north time series + 2025
ax = fig.add_subplot(gs[0, 2])
valid_wn = np.isfinite(wnpsh_n_h)
ax.bar(years[valid_wn], wnpsh_n_h[valid_wn] - np.nanmean(wnpsh_n_h),
       color=np.where(wnpsh_n_h[valid_wn] > np.nanmean(wnpsh_n_h), "#B22222", "#1565C0"),
       alpha=0.7, edgecolor="#333", lw=0.5)
if np.isfinite(metrics_2025["WNPSH_N"]):
    ax.bar(2025, metrics_2025["WNPSH_N"] - np.nanmean(wnpsh_n_h), color="#FF0000",
           edgecolor="#333", lw=1.5, zorder=5)
    ax.text(2025, metrics_2025["WNPSH_N"] - np.nanmean(wnpsh_n_h) + 0.3,
            "2025", ha="center", fontsize=10, fontweight="bold", color="#FF0000")
pct_wn = stats.percentileofscore(wnpsh_n_h[valid_wn], metrics_2025["WNPSH_N"]) if np.isfinite(metrics_2025["WNPSH_N"]) else np.nan
ax.axhline(0, color="#999", lw=0.8)
ax.set_title(f"(c) WNPSH north (Z850≥1510, 115-145°E)\n2025: {metrics_2025['WNPSH_N']:.0f}°N ({pct_wn:.0f}th pct)",
             loc="left", fontweight="bold")
ax.set_xlabel("Year"); ax.set_ylabel("WNPSH_N anomaly (°N)")
despine(ax)

# (d) Gangneung SM time series + 2025
ax = fig.add_subplot(gs[1, 0])
ax.bar(years, sm_hist_event - sm_hist_event.mean(),
       color=np.where(sm_hist_event < sm_hist_event.mean(), "#8B4513", "#2E7D32"),
       alpha=0.7, edgecolor="#333", lw=0.5)
ax.bar(2025, metrics_2025["SM_Gangneung"] - sm_hist_event.mean(), color="#FF0000",
       edgecolor="#333", lw=1.5, zorder=5)
ax.text(2025, metrics_2025["SM_Gangneung"] - sm_hist_event.mean() - 2,
        "2025", ha="center", fontsize=10, fontweight="bold", color="#FF0000")
ax.axhline(0, color="#999", lw=0.8)
ax.set_title(f"(d) Gangneung SM (Aug 19-Sep 8)\n2025: {sm_pct:.0f}th pct (driest)",
             loc="left", fontweight="bold")
ax.set_xlabel("Year"); ax.set_ylabel("SM anomaly (kg/m²)")
despine(ax)

# (e) Scatter: WPJ lat vs WNPSH north + 2025
ax = fig.add_subplot(gs[1, 1])
m = np.isfinite(wnpsh_n_h) & np.isfinite(wpj_lat_h)
ax.scatter(wpj_lat_h[m], wnpsh_n_h[m], s=40, c="#555", alpha=0.5, edgecolors="#333", lw=0.5)
sl2, ic2, r2, p2, _ = stats.linregress(wpj_lat_h[m], wnpsh_n_h[m])
xf = np.linspace(38, 50, 50)
ax.plot(xf, sl2 * xf + ic2, color="#B22222", lw=2.5)
if np.isfinite(metrics_2025["WNPSH_N"]):
    ax.scatter(metrics_2025["WPJ_lat"], metrics_2025["WNPSH_N"],
               s=200, c="#FF0000", marker="*", edgecolors="#333", lw=1, zorder=5)
    ax.annotate("2025", (metrics_2025["WPJ_lat"], metrics_2025["WNPSH_N"]),
                xytext=(5, 5), textcoords="offset points", fontsize=12, fontweight="bold", color="#FF0000")
ax.text(0.05, 0.95, f"r = {r2:+.2f} (p = {p2:.4f})", transform=ax.transAxes, va="top",
        fontsize=13, fontweight="bold")
ax.set_xlabel("WPJ latitude (°N)"); ax.set_ylabel("WNPSH north (°N)")
ax.set_title("(e) WPJ lat → WNPSH northward", loc="left", fontweight="bold")
despine(ax)

# (f) Causal chain schematic
ax = fig.add_subplot(gs[1, 2])
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

bx = dict(boxstyle="round,pad=0.5", lw=2.5)

# Chain: NWP SST → Jet north → WNPSH north → Korea HFD
ax.text(5, 9, f"NWP SST warming\n{metrics_2025.get('NWP_SST', np.nan):.1f}°C ({pct_sst:.0f}th pct)",
        fontsize=11, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#FFCDD2", edgecolor="#B22222")})
ax.annotate("", xy=(5, 7.8), xytext=(5, 8.3),
            arrowprops=dict(arrowstyle="-|>", color="#333", lw=3))

ax.text(5, 7.2, f"WPJ northward + weakened\n{metrics_2025['WPJ_lat']:.0f}°N ({pct_wl:.0f}th pct) | {metrics_2025['WPJ_str']:.0f} m/s",
        fontsize=10, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#FFE0B2", edgecolor="#E07A18")})
ax.annotate("", xy=(5, 5.8), xytext=(5, 6.4),
            arrowprops=dict(arrowstyle="-|>", color="#333", lw=3))

ax.text(5, 5.2, f"WNPSH northward\n{metrics_2025['WNPSH_N']:.0f}°N ({pct_wn:.0f}th pct)",
        fontsize=10, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#C8E6C9", edgecolor="#2E7D32")})
ax.annotate("", xy=(5, 3.8), xytext=(5, 4.4),
            arrowprops=dict(arrowstyle="-|>", color="#333", lw=3))

ax.text(5, 3.2, f"Korea high pressure\n→ subsidence + dry",
        fontsize=10, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#BBDEFB", edgecolor="#1565C0")})
ax.annotate("", xy=(5, 1.8), xytext=(5, 2.4),
            arrowprops=dict(arrowstyle="-|>", color="#333", lw=3))

ax.text(5, 1.2, f"Gangneung Flash Drought\nSM: {sm_pct:.0f}th pct | Aug 19-Sep 8",
        fontsize=11, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#F3E5F5", edgecolor="#7B1FA2")})

ax.set_title("(f) 2025 Causal chain", loc="left", fontweight="bold")

fig.suptitle("2025 Gangneung flash drought: NWP SST → jet northward → WNPSH expansion → drought",
             fontsize=16, fontweight="bold", y=0.96)

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/analysis_2025_causal_chain.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    print(f"Saved: analysis_2025_causal_chain.{ext}")
