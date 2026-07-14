#!/usr/bin/env python3
"""Test all VON redefinition options against HFD and SST.
6 candidates: (mean/min/wnpsh_only) x (H-based/He-based)
Compare with original VON (overlap-based, H-based).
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
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13})
G = 9.80665
Y0, Y1 = 1982, 2024
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
SST_DIR = "/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature"
SMFILE = BASE + "/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)
SAH_TH, WNP_TH = 12520, 5880
VON_W, VON_E = 115, 145


def roll(da):
    return da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")


def detrend_ts(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)


def north_edge(field, latv, lonv, threshold, west, east):
    """Northern edge of field >= threshold in lon range."""
    lm = (lonv >= west) & (lonv <= east)
    rows = (field[:, lm] >= threshold).any(axis=1)
    idx = np.where(rows)[0]
    if len(idx) == 0:
        return np.nan
    if latv[0] > latv[-1]:  # descending
        return float(latv[idx[0]])
    else:  # ascending
        return float(latv[idx[-1]])


# ============================================================
# 1. Compute all VON definitions for each pentad
# ============================================================
print("1. Computing all VON definitions...", flush=True)

# Storage: 7 definitions
names = ["Original\n(overlap, H)", "Mean\n(H-based)", "Min\n(H-based)",
         "WNPSH only\n(H-based)", "Mean\n(He-based)", "Min\n(He-based)",
         "WNPSH only\n(He-based)"]
short_names = ["orig_H", "mean_H", "min_H", "wnpsh_H", "mean_He", "min_He", "wnpsh_He"]
von_all = {k: [] for k in short_names}
voe_ann = []  # keep VOE (H-based, original) for reference

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    data = roll(d.z.sel(level=[200, 500], latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()) / G
    d.close()
    lats = data.latitude.values
    lons = data.longitude.values

    yr_vals = {k: [] for k in short_names}
    yr_voe = []

    ps = pd.Timestamp(f"{y}-07-01")
    while ps <= pd.Timestamp(f"{y}-08-26"):
        pe = ps + pd.Timedelta(days=4)
        td = pd.to_datetime(data.time.values)
        m = (td >= ps) & (td <= pe)
        if m.sum() == 0:
            ps += pd.Timedelta(days=5); continue

        p = data.isel(time=m).mean("time")
        z2 = p.sel(level=200).values
        z5 = p.sel(level=500).values

        # He-based
        z2_zmean = np.nanmean(z2, axis=1, keepdims=True)
        z5_zmean = np.nanmean(z5, axis=1, keepdims=True)
        he200 = z2 - z2_zmean
        he500 = z5 - z5_zmean

        # H-based boundaries
        sah_n_H = north_edge(z2, lats, lons, SAH_TH, VON_W, VON_E)
        wnp_n_H = north_edge(z5, lats, lons, WNP_TH, VON_W, VON_E)

        # He-based boundaries
        sah_n_He = north_edge(he200, lats, lons, 0, VON_W, VON_E)
        wnp_n_He = north_edge(he500, lats, lons, 0, VON_W, VON_E)

        # Original VON (overlap, H-based)
        overlap = (z2 >= SAH_TH) & (z5 >= WNP_TH)
        lon_n = (lons >= VON_W) & (lons <= VON_E)
        ov_n = overlap[:, lon_n]
        if ov_n.any():
            rows = ov_n.any(axis=1); idx = np.where(rows)[0]
            orig = float(lats[idx[0]] if lats[0] > lats[-1] else lats[idx[-1]])
        else:
            orig = np.nan

        yr_vals["orig_H"].append(orig)

        # H-based variants
        if np.isfinite(sah_n_H) and np.isfinite(wnp_n_H):
            yr_vals["mean_H"].append((sah_n_H + wnp_n_H) / 2)
            yr_vals["min_H"].append(min(sah_n_H, wnp_n_H))
        else:
            yr_vals["mean_H"].append(np.nan)
            yr_vals["min_H"].append(np.nan)
        yr_vals["wnpsh_H"].append(wnp_n_H)

        # He-based variants
        if np.isfinite(sah_n_He) and np.isfinite(wnp_n_He):
            yr_vals["mean_He"].append((sah_n_He + wnp_n_He) / 2)
            yr_vals["min_He"].append(min(sah_n_He, wnp_n_He))
        else:
            yr_vals["mean_He"].append(np.nan)
            yr_vals["min_He"].append(np.nan)
        yr_vals["wnpsh_He"].append(wnp_n_He)

        # VOE (original, for reference)
        lat_v = (lats >= 15) & (lats <= 33)
        lon_v = (lons >= 105) & (lons <= 145)
        ov_sub = overlap[np.ix_(lat_v, lon_v)]
        wt = np.cos(np.deg2rad(lats[lat_v]))[:, None]
        yr_voe.append(float(np.sum(ov_sub * wt) / np.sum(wt * np.ones_like(ov_sub))) * 100)

        ps += pd.Timedelta(days=5)

    for k in short_names:
        von_all[k].append(np.nanmean(yr_vals[k]))
    voe_ann.append(np.nanmean(yr_voe))

print("   Done.                    ")

voe_ann = np.array(voe_ann)
for k in short_names:
    von_all[k] = np.array(von_all[k])

# Detrend and standardize
voe_z = detrend_ts(years, voe_ann)
voe_z = (voe_z - np.nanmean(voe_z)) / np.nanstd(voe_z, ddof=1)

von_z = {}
for k in short_names:
    v = detrend_ts(years, von_all[k])
    von_z[k] = (v - np.nanmean(v)) / np.nanstd(v, ddof=1)

# ============================================================
# 2. Load HFD data
# ============================================================
print("2. Loading HFD data...", flush=True)
hfd = xr.open_dataset(SMFILE)
hfd_var = hfd.flash_drought_onset if "flash_drought_onset" in hfd else None

# Compute regional HFD counts from SM data
# Use the pre-computed HFD metrics if available
hfd_file = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/merged_true_overlap_HFD_metrics.csv"
if os.path.exists(hfd_file):
    df_hfd = pd.read_csv(hfd_file)
    print(f"   Loaded HFD metrics: {df_hfd.columns.tolist()}")
    # Extract regional HFD
    hfd_regions = {}
    for reg in ["Korea", "Japan", "SE China"]:
        if "region" in df_hfd.columns:
            sub = df_hfd[df_hfd["region"] == reg].sort_values("year")
            if "hfd_count" in sub.columns:
                hfd_regions[reg] = sub.set_index("year")["hfd_count"]
            elif "total_hfd_pentads" in sub.columns:
                hfd_regions[reg] = sub.set_index("year")["total_hfd_pentads"]
        elif reg.replace(" ", "_").lower() + "_hfd" in df_hfd.columns:
            hfd_regions[reg] = df_hfd.set_index("year")[reg.replace(" ", "_").lower() + "_hfd"]
    print(f"   HFD regions: {list(hfd_regions.keys())}")
else:
    # Try pentad file
    hfd_file2 = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/pentad_true_overlap_HFD_metrics.csv"
    if os.path.exists(hfd_file2):
        df_hfd = pd.read_csv(hfd_file2)
        print(f"   Loaded pentad HFD: {df_hfd.columns.tolist()[:10]}...")
        hfd_regions = {}
        for reg in ["Korea", "Japan", "SE China"]:
            if "region" in df_hfd.columns:
                sub = df_hfd[df_hfd["region"] == reg].sort_values("year")
                for col in ["total_hfd_pentads", "hfd_count", "long_hfd_pentads"]:
                    if col in sub.columns:
                        hfd_regions[reg] = sub.set_index("year")[col]
                        break
        print(f"   HFD regions: {list(hfd_regions.keys())}")
    else:
        print("   WARNING: No HFD file found, using dummy data")
        hfd_regions = {}

# ============================================================
# 3. Load SST sub-regions
# ============================================================
print("3. Loading SST...", flush=True)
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

sst_clim = np.nanmean(sst_all, 0)
sst_anom = sst_all - sst_clim
for j in range(sst_anom.shape[1]):
    for i in range(sst_anom.shape[2]):
        v = sst_anom[:, j, i]; m = np.isfinite(v)
        if m.sum() >= 10:
            r = stats.linregress(years[m], v[m])
            sst_anom[m, j, i] = v[m] - (r.slope * years[m] + r.intercept)

sst_boxes = {
    "Subtrop WP": ((15, 25), (120, 160)),
    "Midlat NWP": ((25, 40), (120, 160)),
    "Kuroshio": ((30, 40), (140, 170)),
}
sst_ts = {}
for name, ((la0, la1), (lo0, lo1)) in sst_boxes.items():
    lm = (sst_lats >= la0) & (sst_lats <= la1)
    lm2 = (sst_lons >= lo0) & (sst_lons <= lo1)
    sst_ts[name] = np.array([np.nanmean(sst_anom[k][np.ix_(lm, lm2)]) for k in range(len(years))])

# ============================================================
# 4. Compute all correlations
# ============================================================
print("\n4. Computing correlations...", flush=True)

print(f"\n{'Definition':20s} | {'r(VOE)':>7s} | {'Korea':>7s} {'Japan':>7s} {'SE Ch':>7s} | {'SubWP':>7s} {'MidNW':>7s} {'Kuro':>7s} | Score")
print("-" * 100)

results = {}
for ki, k in enumerate(short_names):
    v = von_z[k]
    fv = np.isfinite(v) & np.isfinite(voe_z)

    # vs VOE (independence)
    r_voe = stats.pearsonr(v[fv], voe_z[fv])[0] if fv.sum() > 10 else np.nan

    # vs HFD
    r_hfd = {}
    for reg in ["Korea", "Japan", "SE China"]:
        if reg in hfd_regions:
            hfd_y = hfd_regions[reg]
            common_years = np.intersect1d(years, hfd_y.index.values)
            if len(common_years) > 10:
                idx_v = np.array([np.where(years == y)[0][0] for y in common_years])
                idx_h = np.array([hfd_y.loc[y] for y in common_years])
                m = np.isfinite(v[idx_v]) & np.isfinite(idx_h)
                if m.sum() > 10:
                    r_hfd[reg] = stats.pearsonr(v[idx_v][m], idx_h[m])
                else:
                    r_hfd[reg] = (np.nan, np.nan)
            else:
                r_hfd[reg] = (np.nan, np.nan)
        else:
            r_hfd[reg] = (np.nan, np.nan)

    # vs SST
    r_sst = {}
    for sname, sts in sst_ts.items():
        m = np.isfinite(v) & np.isfinite(sts)
        if m.sum() > 10:
            r_sst[sname] = stats.pearsonr(v[m], sts[m])
        else:
            r_sst[sname] = (np.nan, np.nan)

    # Score: sum of |r| for Korea + Japan HFD + Midlat NWP SST + Kuroshio SST
    # Penalize if not independent from VOE (|r_voe| > 0.3)
    score = 0
    for reg in ["Korea", "Japan"]:
        if reg in r_hfd and np.isfinite(r_hfd[reg][0]):
            score += abs(r_hfd[reg][0])
    for sname in ["Midlat NWP", "Kuroshio"]:
        if sname in r_sst and np.isfinite(r_sst[sname][0]):
            score += abs(r_sst[sname][0])
    # Independence bonus (low |r_voe| is good)
    if np.isfinite(r_voe):
        score -= abs(r_voe) * 0.5  # penalty for correlation with VOE

    sig_k = lambda r, p: f"{r:+.3f}*" if p < 0.05 else f"{r:+.3f} "
    r_k = r_hfd.get("Korea", (np.nan, 1))
    r_j = r_hfd.get("Japan", (np.nan, 1))
    r_s = r_hfd.get("SE China", (np.nan, 1))
    r_sw = r_sst.get("Subtrop WP", (np.nan, 1))
    r_mn = r_sst.get("Midlat NWP", (np.nan, 1))
    r_ku = r_sst.get("Kuroshio", (np.nan, 1))

    print(f"{names[ki]:20s} | {r_voe:+.3f}  | {sig_k(r_k[0],r_k[1])} {sig_k(r_j[0],r_j[1])} {sig_k(r_s[0],r_s[1])} | {sig_k(r_sw[0],r_sw[1])} {sig_k(r_mn[0],r_mn[1])} {sig_k(r_ku[0],r_ku[1])} | {score:.3f}")

    results[k] = {"r_voe": r_voe, "r_hfd": r_hfd, "r_sst": r_sst, "score": score}

# ============================================================
# 5. PLOT
# ============================================================
print("\n5. Plotting...", flush=True)
fig, axes = plt.subplots(2, 2, figsize=(15, 11))
fig.subplots_adjust(hspace=0.35, wspace=0.30)

# (a) Score comparison
ax = axes[0, 0]
scores = [results[k]["score"] for k in short_names]
colors = ["#555"] + ["#E07A18"] * 3 + ["#1565C0"] * 3
bars = ax.bar(range(len(short_names)), scores, color=colors, edgecolor="#333", lw=0.8, alpha=0.7)
best_idx = np.argmax(scores)
bars[best_idx].set_alpha(1.0)
bars[best_idx].set_edgecolor("#B22222")
bars[best_idx].set_linewidth(2.5)
ax.set_xticks(range(len(short_names)))
ax.set_xticklabels(names, fontsize=9)
ax.set_ylabel("Score")
ax.set_title("(a) Overall score (HFD + SST - VOE penalty)", fontweight="bold")
ax.text(best_idx, scores[best_idx] + 0.02, "BEST", ha="center", fontweight="bold",
        color="#B22222", fontsize=11)
despine(ax)

# (b) Korea HFD correlation
ax = axes[0, 1]
r_korea = [results[k]["r_hfd"].get("Korea", (np.nan, 1))[0] for k in short_names]
p_korea = [results[k]["r_hfd"].get("Korea", (np.nan, 1))[1] for k in short_names]
ax.bar(range(len(short_names)), r_korea, color=colors, edgecolor="#333", lw=0.8, alpha=0.7)
for i in range(len(short_names)):
    if p_korea[i] < 0.05:
        ax.text(i, r_korea[i] + 0.02, "*", ha="center", fontsize=14, fontweight="bold")
ax.set_xticks(range(len(short_names)))
ax.set_xticklabels(names, fontsize=9)
ax.set_ylabel("Correlation")
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.set_title("(b) vs Korea HFD (* p<0.05)", fontweight="bold")
despine(ax)

# (c) VOE independence
ax = axes[1, 0]
r_voe_vals = [results[k]["r_voe"] for k in short_names]
ax.bar(range(len(short_names)), r_voe_vals, color=colors, edgecolor="#333", lw=0.8, alpha=0.7)
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.axhspan(-0.3, 0.3, color="#2E7D32", alpha=0.08, label="|r|<0.3 (independent)")
ax.set_xticks(range(len(short_names)))
ax.set_xticklabels(names, fontsize=9)
ax.set_ylabel("r(VON, VOE)")
ax.set_title("(c) Independence from VOE (lower = better)", fontweight="bold")
ax.legend(fontsize=9, frameon=False)
despine(ax)

# (d) Midlat NWP SST correlation
ax = axes[1, 1]
r_mid = [results[k]["r_sst"].get("Midlat NWP", (np.nan, 1))[0] for k in short_names]
p_mid = [results[k]["r_sst"].get("Midlat NWP", (np.nan, 1))[1] for k in short_names]
r_kur = [results[k]["r_sst"].get("Kuroshio", (np.nan, 1))[0] for k in short_names]
x = np.arange(len(short_names))
width = 0.35
ax.bar(x - width / 2, r_mid, width, color="#B22222", alpha=0.6, label="Midlat NWP", edgecolor="#333", lw=0.8)
ax.bar(x + width / 2, r_kur, width, color="#2E7D32", alpha=0.6, label="Kuroshio", edgecolor="#333", lw=0.8)
for i in range(len(short_names)):
    if p_mid[i] < 0.05:
        ax.text(i - width / 2, r_mid[i] + 0.02, "*", ha="center", fontsize=14, fontweight="bold", color="#B22222")
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=9)
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.set_ylabel("Correlation")
ax.set_title("(d) vs NWP SST (* p<0.05)", fontweight="bold")
ax.legend(fontsize=9, frameon=True)
despine(ax)

fig.suptitle("VON redefinition test: 7 candidates compared",
             fontsize=15, fontweight="bold")

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/test_VON_redefinition.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
print(f"\nSaved to {OUT}/test_VON_redefinition.{{png,pdf}}")

# Print best
best_k = short_names[best_idx]
print(f"\n=== BEST: {names[best_idx].replace(chr(10),' ')} ({best_k}) ===")
print(f"Score: {results[best_k]['score']:.3f}")
print(f"r(VOE): {results[best_k]['r_voe']:.3f}")
for reg in ["Korea", "Japan"]:
    r, p = results[best_k]["r_hfd"].get(reg, (np.nan, 1))
    print(f"r({reg} HFD): {r:.3f} (p={p:.3f})")
for sn in ["Midlat NWP", "Kuroshio"]:
    r, p = results[best_k]["r_sst"].get(sn, (np.nan, 1))
    print(f"r({sn} SST): {r:.3f} (p={p:.3f})")
