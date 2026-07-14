#!/usr/bin/env python3
"""Lead-lag: spring SST → summer ZE.
Same framework as WPJ lead-lag but targeting ZE.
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

SST_BOXES = {
    "Trop WP\n(5-15N)": ((5, 15), (120, 160)),
    "Subtrop WP\n(15-25N)": ((15, 25), (120, 160)),
    "NWP\n(25-40N)": ((25, 40), (120, 160)),
    "Indian Oc.": ((-10, 20), (60, 100)),
    "Nino3.4": ((-5, 5), (-170, -120)),
    "Phil. Sea\n(10-20N)": ((10, 20), (130, 150)),
}


def roll(da):
    return da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")


# ============================================================
# 1. Compute JA ZE and ME
# ============================================================
print("1. Computing JA ZE and ME...", flush=True)
ze_ann, me_ann = [], []
for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    z200 = roll(d.z.sel(level=200, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time") / G
    z500 = roll(d.z.sel(level=500, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time") / G
    d.close()
    lats = z200.latitude.values; lons = z200.longitude.values

    # ZE
    lat_ze = (lats >= 25) & (lats <= 35) if lats[0] < lats[-1] else (lats <= 35) & (lats >= 25)
    sah_e = [float(lons[np.where(row >= 12480)[0][-1]]) for row in z200.values[lat_ze] if (row >= 12480).any()]
    wnp_w = [float(lons[np.where(row >= 5860)[0][0]]) for row in z500.values[lat_ze] if (row >= 5860).any()]
    ze_ann.append((np.mean(sah_e) - np.mean(wnp_w)) if sah_e and wnp_w else 0)

    # ME
    lat_me = (lats >= 15) & (lats <= 50) if lats[0] < lats[-1] else (lats <= 50) & (lats >= 15)
    lats_me = lats[lat_me]
    lon_sah = (lons >= 100) & (lons <= 140)
    sah_cl = float(lats_me[np.argmax(z200.values[np.ix_(lat_me, lon_sah)].mean(axis=1))])
    lon_wnp = (lons >= 115) & (lons <= 145)
    wnp_cl = float(lats_me[np.argmax(z500.values[np.ix_(lat_me, lon_wnp)].mean(axis=1))])
    me_ann.append((sah_cl + wnp_cl) / 2)

print("   Done.                    ")
ze_ann = np.array(ze_ann); me_ann = np.array(me_ann)

# ============================================================
# 2. Monthly SST → ZE and ME correlations
# ============================================================
print("2. Computing monthly SST lead-lag...", flush=True)

# Detrend targets
def dt(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)

ze_dt = dt(years, ze_ann)
me_dt = dt(years, me_ann)

months_all = list(range(1, 13))
month_labels = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]

r_ze_monthly = {}
r_me_monthly = {}

for bname, ((la0, la1), (lo0, lo1)) in SST_BOXES.items():
    r_ze_list, r_me_list = [], []
    for mo in months_all:
        ts = []
        for y in years:
            f = f"{SST_DIR}/ERA5m_{y}{mo:02d}.nc"
            if os.path.exists(f):
                sst = roll(xr.open_dataset(f).sst.squeeze().load())
                slat = sst.latitude.values; slon = sst.longitude.values
                lms = (slat >= la0) & (slat <= la1); lmo = (slon >= lo0) & (slon <= lo1)
                ts.append(float(np.nanmean(sst.values[np.ix_(lms, lmo)])))
            else:
                ts.append(np.nan)
        ts = np.array(ts)
        ts_dt = dt(years, ts)
        m = np.isfinite(ts_dt) & np.isfinite(ze_dt)
        r_ze_list.append(stats.pearsonr(ts_dt[m], ze_dt[m])[0] if m.sum() > 10 else np.nan)
        m2 = np.isfinite(ts_dt) & np.isfinite(me_dt)
        r_me_list.append(stats.pearsonr(ts_dt[m2], me_dt[m2])[0] if m2.sum() > 10 else np.nan)
    r_ze_monthly[bname] = np.array(r_ze_list)
    r_me_monthly[bname] = np.array(r_me_list)

# Print table
print("\n=== Monthly SST → JA ZE (detrended) ===")
print(f"{'Box':18s}", end="")
for ml in month_labels: print(f" {ml:>5s}", end="")
print()
for bname in SST_BOXES:
    bn = bname.replace("\n", " ")
    print(f"{bn:18s}", end="")
    for r in r_ze_monthly[bname]:
        sig = "*" if abs(r) > 0.30 else " "  # approx p<0.05
        print(f" {r:+.2f}{sig}", end="")
    print()

print("\n=== Monthly SST → JA ME (detrended) ===")
print(f"{'Box':18s}", end="")
for ml in month_labels: print(f" {ml:>5s}", end="")
print()
for bname in SST_BOXES:
    bn = bname.replace("\n", " ")
    print(f"{bn:18s}", end="")
    for r in r_me_monthly[bname]:
        sig = "*" if abs(r) > 0.30 else " "
        print(f" {r:+.2f}{sig}", end="")
    print()

# ============================================================
# 3. PLOT
# ============================================================
print("\n3. Plotting...", flush=True)
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.subplots_adjust(hspace=0.35, wspace=0.30)

colors = {"Trop WP\n(5-15N)": "#B22222", "Subtrop WP\n(15-25N)": "#E07A18",
          "NWP\n(25-40N)": "#6A3D9A", "Indian Oc.": "#2E7D32",
          "Nino3.4": "#1565C0", "Phil. Sea\n(10-20N)": "#FF6F00"}

# (a) Monthly SST → ZE
ax = axes[0, 0]
for bname in SST_BOXES:
    ax.plot(months_all, r_ze_monthly[bname], "o-", color=colors[bname], lw=2, markersize=6,
            label=bname.replace("\n", " "), alpha=0.8)
ax.axhline(0, color="#999", lw=0.8)
ax.axhline(0.30, color="#999", lw=0.8, ls=":")
ax.axhline(-0.30, color="#999", lw=0.8, ls=":")
ax.axvspan(7, 8, color="#FFE0B2", alpha=0.3)
ax.set_xticks(months_all); ax.set_xticklabels(month_labels)
ax.set_ylabel("r(SST, JA ZE)")
ax.set_title("(a) Monthly SST → JA ZE (detrended)\n(east-west overlap)", loc="left", fontweight="bold")
ax.legend(fontsize=8, frameon=True, ncol=2); despine(ax)

# (b) Monthly SST → ME
ax = axes[0, 1]
for bname in SST_BOXES:
    ax.plot(months_all, r_me_monthly[bname], "o-", color=colors[bname], lw=2, markersize=6,
            label=bname.replace("\n", " "), alpha=0.8)
ax.axhline(0, color="#999", lw=0.8)
ax.axhline(0.30, color="#999", lw=0.8, ls=":")
ax.axhline(-0.30, color="#999", lw=0.8, ls=":")
ax.axvspan(7, 8, color="#FFE0B2", alpha=0.3)
ax.set_xticks(months_all); ax.set_xticklabels(month_labels)
ax.set_ylabel("r(SST, JA ME)")
ax.set_title("(b) Monthly SST → JA ME (detrended)\n(northward extent)", loc="left", fontweight="bold")
ax.legend(fontsize=8, frameon=True, ncol=2); despine(ax)

# (c) Best leading scatter for ZE
ax = axes[1, 0]
# Find which box has strongest MAM→ZE
best_box_ze = max(SST_BOXES.keys(),
                   key=lambda bn: abs(np.nanmean(r_ze_monthly[bn][2:5])))  # MAM months
bn_flat = best_box_ze.replace("\n", " ")
(la0, la1), (lo0, lo1) = SST_BOXES[best_box_ze]
lm = (sst.latitude.values >= la0) & (sst.latitude.values <= la1)
lo_m = (sst.longitude.values >= lo0) & (sst.longitude.values <= lo1)

# Load MAM SST for best box
mam_ts = []
for y in years:
    vals = []
    for mo in [3, 4, 5]:
        f = f"{SST_DIR}/ERA5m_{y}{mo:02d}.nc"
        if os.path.exists(f):
            s = roll(xr.open_dataset(f).sst.squeeze().load())
            slat = s.latitude.values; slon = s.longitude.values
            lms2 = (slat >= la0) & (slat <= la1); lmo2 = (slon >= lo0) & (slon <= lo1)
            vals.append(float(np.nanmean(s.values[np.ix_(lms2, lmo2)])))
    mam_ts.append(np.mean(vals) if vals else np.nan)
mam_ts = np.array(mam_ts)
mam_dt = dt(years, mam_ts)

m = np.isfinite(mam_dt) & np.isfinite(ze_dt)
ax.scatter(mam_dt[m], ze_dt[m], s=45, c=colors[best_box_ze], alpha=0.6, edgecolors="#333", lw=0.5)
sl, ic, r, p, _ = stats.linregress(mam_dt[m], ze_dt[m])
xf = np.linspace(mam_dt[m].min(), mam_dt[m].max(), 50)
ax.plot(xf, sl * xf + ic, color=colors[best_box_ze], lw=2.5)
sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else " n.s."
ax.text(0.05, 0.95, f"r = {r:+.2f}{sig}\n(p = {p:.4f})", transform=ax.transAxes, va="top",
        fontsize=13, fontweight="bold", color=colors[best_box_ze],
        bbox=dict(facecolor="white", edgecolor=colors[best_box_ze], alpha=0.9, pad=3))
ax.set_xlabel(f"MAM {bn_flat} SST anomaly (K, detrended)")
ax.set_ylabel("JA ZE anomaly (deg, detrended)")
ax.set_title(f"(c) MAM {bn_flat} → JA ZE\n(spring SST predicts summer ZE?)", loc="left", fontweight="bold")
despine(ax)

# (d) Comparison summary: ZE vs ME drivers
ax = axes[1, 1]
# MAM average correlation for each box
x = np.arange(len(SST_BOXES))
bnames = list(SST_BOXES.keys())
w = 0.35
mam_ze = [np.nanmean(r_ze_monthly[bn][2:5]) for bn in bnames]  # MAM months (idx 2,3,4)
mam_me = [np.nanmean(r_me_monthly[bn][2:5]) for bn in bnames]
ax.bar(x - w / 2, mam_ze, w, color="#E07A18", alpha=0.7, label="MAM → ZE", edgecolor="#333", lw=0.8)
ax.bar(x + w / 2, mam_me, w, color="#B22222", alpha=0.7, label="MAM → ME", edgecolor="#333", lw=0.8)
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.axhline(0.30, color="#999", ls=":", lw=0.8)
ax.axhline(-0.30, color="#999", ls=":", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([bn.replace("\n", " ") for bn in bnames], fontsize=9)
ax.set_ylabel("MAM correlation (detrended)")
ax.set_title("(d) MAM SST → ZE vs ME\n(different SST drivers?)", loc="left", fontweight="bold")
ax.legend(fontsize=10, frameon=True); despine(ax)

fig.suptitle("Lead-lag: spring SST → summer ZE and ME (independent drivers?)",
             fontsize=16, fontweight="bold")

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/analysis_SST_lead_ZE_ME.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    print(f"Saved: analysis_SST_lead_ZE_ME.{ext}")
