#!/usr/bin/env python3
"""Sensitivity test: H-based (Z500≥5880, Z200≥12520) vs He-based (He≥0) VOE/VON.
He = eddy geopotential height = H - zonal_mean(H) at each latitude.
Following He et al. (2015, Sci. Rep.).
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
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
SST_DIR = "/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)
SAH_TH, WNP_TH = 12520, 5880


def roll(da):
    return da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")


def detrend_ts(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)


def compute_voe_von(z2, z5, lats, lons):
    """Compute VOE and VON from overlap mask."""
    overlap = z2 & z5  # both are boolean masks

    # VOE: overlap coverage in 15-33N, 105-145E
    lat_v = (lats >= 15) & (lats <= 33)
    lon_v = (lons >= 105) & (lons <= 145)
    ov_sub = overlap[np.ix_(lat_v, lon_v)]
    wt = np.cos(np.deg2rad(lats[lat_v]))[:, None]
    voe = float(np.sum(ov_sub * wt) / np.sum(wt * np.ones_like(ov_sub))) * 100

    # VON: northernmost overlap latitude in 115-145E
    lon_n = (lons >= 115) & (lons <= 145)
    ov_n = overlap[:, lon_n]
    if ov_n.any():
        rows = ov_n.any(axis=1)
        idx = np.where(rows)[0]
        von = float(lats[idx[0]] if lats[0] > lats[-1] else lats[idx[-1]])
    else:
        von = np.nan
    return voe, von


# ============================================================
# 1. Compute VOE/VON with both definitions
# ============================================================
print("1. Computing VOE/VON with H-based and He-based definitions...", flush=True)

voe_H, von_H = [], []  # traditional H-based
voe_He, von_He = [], []  # eddy He-based

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    # Load FULL longitude range for zonal mean computation
    data = (d.z.sel(level=[200, 500], latitude=slice(60, 5),
                    time=slice(f"{y}-07-01", f"{y}-08-31")).load()) / G
    data = roll(data)
    d.close()
    lats = data.latitude.values
    lons = data.longitude.values

    yr_voe_H, yr_von_H = [], []
    yr_voe_He, yr_von_He = [], []

    ps = pd.Timestamp(f"{y}-07-01")
    while ps <= pd.Timestamp(f"{y}-08-26"):
        pe = ps + pd.Timedelta(days=4)
        td = pd.to_datetime(data.time.values)
        m = (td >= ps) & (td <= pe)
        if m.sum() == 0:
            ps += pd.Timedelta(days=5); continue

        p = data.isel(time=m).mean("time")
        z2_abs = p.sel(level=200).values  # absolute Z200
        z5_abs = p.sel(level=500).values  # absolute Z500

        # --- H-based definition ---
        sah_H = z2_abs >= SAH_TH
        wnp_H = z5_abs >= WNP_TH
        voe_val, von_val = compute_voe_von(sah_H, wnp_H, lats, lons)
        yr_voe_H.append(voe_val)
        yr_von_H.append(von_val)

        # --- He-based definition ---
        # He = H - zonal_mean(H) at each latitude
        z2_zmean = np.nanmean(z2_abs, axis=1, keepdims=True)  # zonal mean
        z5_zmean = np.nanmean(z5_abs, axis=1, keepdims=True)
        he200 = z2_abs - z2_zmean  # eddy Z200
        he500 = z5_abs - z5_zmean  # eddy Z500

        sah_He = he200 >= 0  # SAH: He200 ≥ 0
        wnp_He = he500 >= 0  # WNPSH: He500 ≥ 0
        voe_val, von_val = compute_voe_von(sah_He, wnp_He, lats, lons)
        yr_voe_He.append(voe_val)
        yr_von_He.append(von_val)

        ps += pd.Timedelta(days=5)

    voe_H.append(np.nanmean(yr_voe_H))
    von_H.append(np.nanmean(yr_von_H))
    voe_He.append(np.nanmean(yr_voe_He))
    von_He.append(np.nanmean(yr_von_He))

print("   Done.                    ")

voe_H = np.array(voe_H); von_H = np.array(von_H)
voe_He = np.array(voe_He); von_He = np.array(von_He)

# Detrend and standardize
voe_H_z = detrend_ts(years, voe_H); voe_H_z = (voe_H_z - np.nanmean(voe_H_z)) / np.nanstd(voe_H_z, ddof=1)
von_H_z = detrend_ts(years, von_H); von_H_z = (von_H_z - np.nanmean(von_H_z)) / np.nanstd(von_H_z, ddof=1)
voe_He_z = detrend_ts(years, voe_He); voe_He_z = (voe_He_z - np.nanmean(voe_He_z)) / np.nanstd(voe_He_z, ddof=1)
von_He_z = detrend_ts(years, von_He); von_He_z = (von_He_z - np.nanmean(von_He_z)) / np.nanstd(von_He_z, ddof=1)

# ============================================================
# 2. Compare H-based vs He-based
# ============================================================
print("\n=== H-based vs He-based comparison ===")
fv = np.isfinite(voe_H_z) & np.isfinite(voe_He_z)
fn = np.isfinite(von_H_z) & np.isfinite(von_He_z)
r_voe, p_voe = stats.pearsonr(voe_H_z[fv], voe_He_z[fv])
r_von, p_von = stats.pearsonr(von_H_z[fn], von_He_z[fn])
print(f"r(VOE_H, VOE_He) = {r_voe:.3f} (p={p_voe:.1e})")
print(f"r(VON_H, VON_He) = {r_von:.3f} (p={p_von:.1e})")

# Independence check
fv2 = np.isfinite(voe_He_z) & np.isfinite(von_He_z)
r_voe_von_He = stats.pearsonr(voe_He_z[fv2], von_He_z[fv2])
print(f"r(VOE_He, VON_He) = {r_voe_von_He[0]:.3f} (p={r_voe_von_He[1]:.3f})")

# ============================================================
# 3. SST sub-region correlations with He-based indices
# ============================================================
print("\n2. Loading SST for sub-region correlations...", flush=True)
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

# Detrend SST
sst_clim = np.nanmean(sst_all, 0)
sst_anom = sst_all - sst_clim
for j in range(sst_anom.shape[1]):
    for i in range(sst_anom.shape[2]):
        v = sst_anom[:, j, i]; m = np.isfinite(v)
        if m.sum() >= 10:
            r = stats.linregress(years[m], v[m])
            sst_anom[m, j, i] = v[m] - (r.slope * years[m] + r.intercept)

boxes = {
    "Trop. WP\n(5-15N)": ((5, 15), (120, 160)),
    "Subtrop. WP\n(15-25N)": ((15, 25), (120, 160)),
    "Midlat NWP\n(25-40N)": ((25, 40), (120, 160)),
    "Kuroshio\n(30-40N)": ((30, 40), (140, 170)),
    "Phil. Sea\n(10-20N)": ((10, 20), (130, 150)),
}

print(f"\n{'Box':25s} | {'VOE_H':>8s} {'VOE_He':>8s} | {'VON_H':>8s} {'VON_He':>8s}")
print("-" * 70)
box_data = {}
for name, ((la0, la1), (lo0, lo1)) in boxes.items():
    lm = (sst_lats >= la0) & (sst_lats <= la1)
    lm2 = (sst_lons >= lo0) & (sst_lons <= lo1)
    ts = np.array([np.nanmean(sst_anom[k][np.ix_(lm, lm2)]) for k in range(len(years))])

    mv = np.isfinite(ts) & np.isfinite(voe_H_z) & np.isfinite(voe_He_z)
    mn = np.isfinite(ts) & np.isfinite(von_H_z) & np.isfinite(von_He_z)

    r_voe_h = stats.pearsonr(ts[mv], voe_H_z[mv])
    r_voe_he = stats.pearsonr(ts[mv], voe_He_z[mv])
    r_von_h = stats.pearsonr(ts[mn], von_H_z[mn])
    r_von_he = stats.pearsonr(ts[mn], von_He_z[mn])

    name_flat = name.replace("\n", " ")
    sig_vh = "*" if r_voe_h[1] < 0.05 else " "
    sig_vhe = "*" if r_voe_he[1] < 0.05 else " "
    sig_nh = "*" if r_von_h[1] < 0.05 else " "
    sig_nhe = "*" if r_von_he[1] < 0.05 else " "
    print(f"{name_flat:25s} | {r_voe_h[0]:+.3f}{sig_vh} {r_voe_he[0]:+.3f}{sig_vhe} | {r_von_h[0]:+.3f}{sig_nh} {r_von_he[0]:+.3f}{sig_nhe}")
    box_data[name] = {
        "voe_h": r_voe_h, "voe_he": r_voe_he,
        "von_h": r_von_h, "von_he": r_von_he
    }

# ============================================================
# 4. PLOT
# ============================================================
print("\n3. Plotting...", flush=True)
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
fig.subplots_adjust(hspace=0.35, wspace=0.30)

# (a) VOE scatter: H vs He
ax = axes[0, 0]
ax.scatter(voe_H_z[fv], voe_He_z[fv], s=30, c="#E07A18", alpha=0.7, edgecolors="#333", lw=0.5)
for i in range(len(years)):
    if fv[i]:
        ax.annotate(str(years[i])[-2:], (voe_H_z[i], voe_He_z[i]), fontsize=7, alpha=0.5)
ax.plot([-3, 3], [-3, 3], "k--", lw=0.8, alpha=0.5)
ax.text(0.05, 0.95, f"r = {r_voe:.3f}", transform=ax.transAxes, va="top",
        fontsize=13, fontweight="bold")
ax.set_xlabel("VOE (H-based, SD)")
ax.set_ylabel("VOE (He-based, SD)")
ax.set_title("(a) VOE: H-based vs He-based", fontweight="bold")
despine(ax)

# (b) VON scatter: H vs He
ax = axes[0, 1]
ax.scatter(von_H_z[fn], von_He_z[fn], s=30, c="#B22222", alpha=0.7, edgecolors="#333", lw=0.5)
for i in range(len(years)):
    if fn[i]:
        ax.annotate(str(years[i])[-2:], (von_H_z[i], von_He_z[i]), fontsize=7, alpha=0.5)
ax.plot([-3, 3], [-3, 3], "k--", lw=0.8, alpha=0.5)
ax.text(0.05, 0.95, f"r = {r_von:.3f}", transform=ax.transAxes, va="top",
        fontsize=13, fontweight="bold")
ax.set_xlabel("VON (H-based, SD)")
ax.set_ylabel("VON (He-based, SD)")
ax.set_title("(b) VON: H-based vs He-based", fontweight="bold")
despine(ax)

# (c) Time series comparison
ax = axes[0, 2]
ax.plot(years, von_H_z, color="#B22222", lw=2, label="VON (H-based)", alpha=0.8)
ax.plot(years, von_He_z, color="#B22222", lw=2, ls="--", label="VON (He-based)", alpha=0.8)
ax.plot(years, voe_H_z, color="#E07A18", lw=2, label="VOE (H-based)", alpha=0.8)
ax.plot(years, voe_He_z, color="#E07A18", lw=2, ls="--", label="VOE (He-based)", alpha=0.8)
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.set_xlabel("Year")
ax.set_ylabel("Standardized index (SD)")
ax.set_title("(c) Time series comparison", fontweight="bold")
ax.legend(fontsize=9, frameon=True, ncol=2)
despine(ax)

# (d) SST bar chart: VOE comparison
ax = axes[1, 0]
keys = list(boxes.keys())
x = np.arange(len(keys))
width = 0.35
rv_h = [box_data[k]["voe_h"][0] for k in keys]
rv_he = [box_data[k]["voe_he"][0] for k in keys]
ax.bar(x - width / 2, rv_h, width, color="#E07A18", alpha=0.6, label="VOE (H-based)", edgecolor="#333", lw=0.8)
ax.bar(x + width / 2, rv_he, width, color="#E07A18", alpha=0.3, label="VOE (He-based)",
       edgecolor="#E07A18", lw=1.5, hatch="//")
for i in range(len(keys)):
    if box_data[keys[i]]["voe_h"][1] < 0.05:
        ax.text(i - width / 2, rv_h[i] + 0.02, "*", ha="center", fontsize=14, fontweight="bold", color="#E07A18")
    if box_data[keys[i]]["voe_he"][1] < 0.05:
        ax.text(i + width / 2, rv_he[i] + 0.02, "*", ha="center", fontsize=14, fontweight="bold", color="#B22222")
ax.set_xticks(x); ax.set_xticklabels(keys, fontsize=9)
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.set_ylabel("Correlation")
ax.set_title("(d) SST vs VOE: H vs He", fontweight="bold")
ax.legend(fontsize=9, frameon=True)
despine(ax)

# (e) SST bar chart: VON comparison
ax = axes[1, 1]
rn_h = [box_data[k]["von_h"][0] for k in keys]
rn_he = [box_data[k]["von_he"][0] for k in keys]
ax.bar(x - width / 2, rn_h, width, color="#B22222", alpha=0.6, label="VON (H-based)", edgecolor="#333", lw=0.8)
ax.bar(x + width / 2, rn_he, width, color="#B22222", alpha=0.3, label="VON (He-based)",
       edgecolor="#B22222", lw=1.5, hatch="//")
for i in range(len(keys)):
    if box_data[keys[i]]["von_h"][1] < 0.05:
        ax.text(i - width / 2, rn_h[i] + 0.02, "*", ha="center", fontsize=14, fontweight="bold", color="#B22222")
    if box_data[keys[i]]["von_he"][1] < 0.05:
        ax.text(i + width / 2, rn_he[i] + 0.02, "*", ha="center", fontsize=14, fontweight="bold", color="#1565C0")
ax.set_xticks(x); ax.set_xticklabels(keys, fontsize=9)
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.set_ylabel("Correlation")
ax.set_title("(e) SST vs VON: H vs He", fontweight="bold")
ax.legend(fontsize=9, frameon=True)
despine(ax)

# (f) Summary
ax = axes[1, 2]
ax.axis("off")
summary = (
    f"SENSITIVITY TEST RESULTS\n"
    f"{'=' * 35}\n\n"
    f"Index consistency:\n"
    f"  r(VOE_H, VOE_He) = {r_voe:.3f}\n"
    f"  r(VON_H, VON_He) = {r_von:.3f}\n\n"
    f"Independence preserved:\n"
    f"  r(VOE_He, VON_He) = {r_voe_von_He[0]:.3f}\n\n"
    f"SST structure preserved:\n"
)
# Check if same boxes are significant
same_voe = sum(1 for k in keys if (box_data[k]["voe_h"][1] < 0.05) == (box_data[k]["voe_he"][1] < 0.05))
same_von = sum(1 for k in keys if (box_data[k]["von_h"][1] < 0.05) == (box_data[k]["von_he"][1] < 0.05))
summary += f"  VOE: {same_voe}/{len(keys)} boxes same significance\n"
summary += f"  VON: {same_von}/{len(keys)} boxes same significance\n\n"

if r_voe > 0.8 and r_von > 0.8:
    verdict = "ROBUST\nResults hold with He-based definition"
    vcolor = "#2E7D32"
elif r_voe > 0.6 and r_von > 0.6:
    verdict = "MOSTLY ROBUST\nMinor differences but key patterns hold"
    vcolor = "#E07A18"
else:
    verdict = "SENSITIVE\nResults depend on definition choice"
    vcolor = "#B22222"

ax.text(0.5, 0.85, summary, transform=ax.transAxes, va="top", ha="center",
        fontsize=11, family="monospace",
        bbox=dict(facecolor="#FAFAFA", edgecolor="#999", pad=8))
ax.text(0.5, 0.12, verdict, transform=ax.transAxes, va="center", ha="center",
        fontsize=13, fontweight="bold", color=vcolor,
        bbox=dict(facecolor="white", edgecolor=vcolor, pad=8, lw=2.5))
ax.set_title("(f) Assessment", fontweight="bold")

fig.suptitle("Sensitivity: H-based (Z500≥5880) vs He-based (eddy GPH≥0) VOE/VON\n"
             "Following He et al. (2015, Sci. Rep.)",
             fontsize=15, fontweight="bold")

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/sensitivity_He_vs_H_definition.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
print(f"\nSaved to {OUT}/sensitivity_He_vs_H_definition.{{png,pdf}}")
