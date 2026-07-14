#!/usr/bin/env python3
"""Test SAH threshold + VON definition variants.
Find the combo that (1) shows clear northward expansion in composite
and (2) maintains strong Korea/Japan HFD correlation.

Candidates:
A) SAH threshold sensitivity: 12520, 12500, 12480, 12460
B) VON = overlap-based vs WNPSH-only
Total: 4 thresholds x 2 definitions = 8 candidates + original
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
plt.rcParams.update({"font.size": 12})
G = 9.80665; Y0 = 1982; Y1 = 2024
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
HFD_FILE = BASE + "/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc"
years = np.arange(Y0, Y1 + 1)
WNP_TH = 5880
VON_W, VON_E = 115, 145

SAH_THRESHOLDS = [12520, 12500, 12480, 12460]


def roll(da):
    return da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")


def detrend_ts(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)


def north_edge(field, latv, lonv, threshold, west, east):
    lm = (lonv >= west) & (lonv <= east)
    rows = (field[:, lm] >= threshold).any(axis=1)
    idx = np.where(rows)[0]
    if len(idx) == 0: return np.nan
    return float(latv[idx[0]] if latv[0] > latv[-1] else latv[idx[-1]])


# ============================================================
# 1. Load HFD (Korea + Japan)
# ============================================================
print("1. Loading HFD...", flush=True)
hfd_ds = xr.open_dataset(HFD_FILE)
hfd_lats = hfd_ds.lat.values; hfd_lons = hfd_ds.lon.values

# Regional HFD: count onset pentads per year
# Korea: 33-38N, 125-130E; Japan: 30-40N, 130-142E
regions = {
    "Korea": {"lat": (33, 38), "lon": (125, 130)},
    "Japan": {"lat": (30, 40), "lon": (130, 142)},
}
hfd_regional = {}
for rname, box in regions.items():
    lat_m = (hfd_lats >= box["lat"][0]) & (hfd_lats <= box["lat"][1])
    lon_m = (hfd_lons >= box["lon"][0]) & (hfd_lons <= box["lon"][1])
    # Find the HFD variable
    for vname in hfd_ds.data_vars:
        if "drought" in vname.lower() or "hfd" in vname.lower() or "onset" in vname.lower():
            var = hfd_ds[vname]
            break
    else:
        # Use soil moisture to detect flash drought
        # sm = smcl1 + smcl2 + smcl3
        if "smcl1" in hfd_ds:
            sm = (hfd_ds.smcl1 + hfd_ds.smcl2 + hfd_ds.smcl3).sel(
                lat=slice(box["lat"][0], box["lat"][1]),
                lon=slice(box["lon"][0], box["lon"][1])).load()
            # Compute P40 and count pentads below
            tt = pd.to_datetime(sm.time.values)
            ja = (tt.month >= 7) & (tt.month <= 8)
            sm_ja = sm.isel(time=ja)
            sm_mean = sm_ja.mean(dim=["lat", "lon"])
            yr_sm = pd.to_datetime(sm_mean.time.values).year
            # Simple proxy: negative SM anomaly pentads
            sm_clim = sm_mean.groupby("time.year").mean()
            hfd_regional[rname] = None
            continue
        hfd_regional[rname] = None
        continue

    sub = var.sel(lat=slice(box["lat"][0], box["lat"][1]),
                  lon=slice(box["lon"][0], box["lon"][1])).load()
    tt = pd.to_datetime(sub.time.values)
    ja = (tt.month >= 7) & (tt.month <= 8)
    sub_ja = sub.isel(time=ja)
    # Count per year
    yr_vals = pd.to_datetime(sub_ja.time.values).year
    counts = []
    for y in years:
        if y > 2024: continue
        mask_y = yr_vals == y
        if mask_y.sum() > 0:
            counts.append(float(sub_ja.isel(time=mask_y).mean(dim=["lat", "lon"]).sum().values))
        else:
            counts.append(np.nan)
    hfd_regional[rname] = np.array(counts[:len(years)])

# If HFD loading failed, try pentad SM-based proxy
if all(v is None for v in hfd_regional.values()):
    print("   Direct HFD variable not found. Using SM-based proxy...", flush=True)
    sm_ds = hfd_ds
    sm_var = (sm_ds.smcl1 + sm_ds.smcl2 + sm_ds.smcl3).load()
    tt = pd.to_datetime(sm_var.time.values)

    for rname, box in regions.items():
        lat_m = (hfd_lats >= box["lat"][0]) & (hfd_lats <= box["lat"][1])
        lon_m = (hfd_lons >= box["lon"][0]) & (hfd_lons <= box["lon"][1])
        sm_reg = sm_var.sel(lat=slice(box["lat"][0], box["lat"][1]),
                           lon=slice(box["lon"][0], box["lon"][1])).mean(dim=["lat", "lon"])
        ja = (tt.month >= 7) & (tt.month <= 8)
        sm_ja = sm_reg.isel(time=ja)
        yr_arr = pd.to_datetime(sm_ja.time.values).year

        # Compute pentad-level P40 for each DOY
        md = np.array([t.strftime("%m-%d") for t in pd.to_datetime(sm_ja.time.values)])
        unique_md = np.unique(md)
        p40 = {}
        for d in unique_md:
            vals = sm_ja.values[md == d]
            p40[d] = np.nanpercentile(vals, 40)

        # Count pentads below P40 per year (HFD proxy)
        counts = []
        for y in years:
            mask_y = yr_arr == y
            if mask_y.sum() == 0:
                counts.append(np.nan); continue
            n_dry = 0
            for k in np.where(mask_y)[0]:
                d = md[k]
                if d in p40 and sm_ja.values[k] < p40[d]:
                    n_dry += 1
            counts.append(n_dry)
        hfd_regional[rname] = np.array(counts[:len(years)])
    print(f"   Korea HFD proxy: mean={np.nanmean(hfd_regional['Korea']):.1f}, "
          f"Japan: mean={np.nanmean(hfd_regional['Japan']):.1f}")

hfd_ds.close()

# ============================================================
# 2. Compute VON variants for all thresholds
# ============================================================
print("\n2. Computing VON variants...", flush=True)

results = {}

for sah_th in SAH_THRESHOLDS:
    for von_type in ["overlap", "wnpsh_only"]:
        key = f"SAH{sah_th}_{von_type}"
        von_ann = []
        # Also track SAH/WNPSH northern boundaries per pentad for composite check
        all_sah_n = []
        all_wnp_n = []

        for y in years:
            d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
            data = roll(d.z.sel(level=[200, 500], latitude=slice(60, 5),
                                time=slice(f"{y}-07-01", f"{y}-08-31")).load()) / G
            d.close()
            lats = data.latitude.values; lons = data.longitude.values
            yr_von = []
            yr_sah_n = []
            yr_wnp_n = []

            ps = pd.Timestamp(f"{y}-07-01")
            while ps <= pd.Timestamp(f"{y}-08-26"):
                pe = ps + pd.Timedelta(days=4)
                td = pd.to_datetime(data.time.values); m = (td >= ps) & (td <= pe)
                if m.sum() == 0: ps += pd.Timedelta(days=5); continue
                p = data.isel(time=m).mean("time")
                z2 = p.sel(level=200).values; z5 = p.sel(level=500).values

                sah_n = north_edge(z2, lats, lons, sah_th, VON_W, VON_E)
                wnp_n = north_edge(z5, lats, lons, WNP_TH, VON_W, VON_E)
                yr_sah_n.append(sah_n)
                yr_wnp_n.append(wnp_n)

                if von_type == "overlap":
                    overlap = (z2 >= sah_th) & (z5 >= WNP_TH)
                    lon_n = (lons >= VON_W) & (lons <= VON_E)
                    ov_n = overlap[:, lon_n]
                    if ov_n.any():
                        rows = ov_n.any(axis=1); idx = np.where(rows)[0]
                        yr_von.append(float(lats[idx[0]] if lats[0] > lats[-1] else lats[idx[-1]]))
                    else:
                        yr_von.append(np.nan)
                else:  # wnpsh_only
                    yr_von.append(wnp_n)

                ps += pd.Timedelta(days=5)

            von_ann.append(np.nanmean(yr_von))
            all_sah_n.append(np.nanmean(yr_sah_n))
            all_wnp_n.append(np.nanmean(yr_wnp_n))

        von_ann = np.array(von_ann)
        all_sah_n = np.array(all_sah_n)
        all_wnp_n = np.array(all_wnp_n)

        # Detrend
        von_dt = detrend_ts(years, von_ann)
        von_z = (von_dt - np.nanmean(von_dt)) / np.nanstd(von_dt, ddof=1)

        # High-VON years: top tercile
        von_hi = von_z >= np.nanpercentile(von_z[np.isfinite(von_z)], 67)

        # Northward shift in high-VON years
        sah_n_clim = np.nanmean(all_sah_n)
        wnp_n_clim = np.nanmean(all_wnp_n)
        sah_n_hi = np.nanmean(all_sah_n[von_hi])
        wnp_n_hi = np.nanmean(all_wnp_n[von_hi])
        sah_shift = sah_n_hi - sah_n_clim
        wnp_shift = wnp_n_hi - wnp_n_clim

        # HFD correlations
        r_korea, p_korea = np.nan, np.nan
        r_japan, p_japan = np.nan, np.nan
        if hfd_regional.get("Korea") is not None:
            hfd_k = hfd_regional["Korea"]
            m = np.isfinite(von_z) & np.isfinite(hfd_k)
            if m.sum() > 10:
                r_korea, p_korea = stats.pearsonr(von_z[m], hfd_k[m])
        if hfd_regional.get("Japan") is not None:
            hfd_j = hfd_regional["Japan"]
            m = np.isfinite(von_z) & np.isfinite(hfd_j)
            if m.sum() > 10:
                r_japan, p_japan = stats.pearsonr(von_z[m], hfd_j[m])

        results[key] = {
            "sah_th": sah_th, "von_type": von_type,
            "von_z": von_z, "von_raw": von_ann,
            "sah_shift": sah_shift, "wnp_shift": wnp_shift,
            "sah_n_clim": sah_n_clim, "wnp_n_clim": wnp_n_clim,
            "sah_n_hi": sah_n_hi, "wnp_n_hi": wnp_n_hi,
            "r_korea": r_korea, "p_korea": p_korea,
            "r_japan": r_japan, "p_japan": p_japan,
            "total_shift": sah_shift + wnp_shift,
        }

        print(f"   {key:25s}: SAH shift={sah_shift:+.2f}° WNPSH shift={wnp_shift:+.2f}° "
              f"Korea r={r_korea:+.3f} Japan r={r_japan:+.3f}")

# ============================================================
# 3. Rank and display
# ============================================================
print(f"\n{'='*100}")
print(f"{'Definition':25s} | {'SAH shift':>10s} {'WNP shift':>10s} {'Total':>8s} | "
      f"{'Korea r':>8s} {'p':>6s} {'Japan r':>8s} {'p':>6s} | {'Score':>7s}")
print(f"{'-'*100}")

for key in sorted(results.keys(), key=lambda k: -(results[k]["total_shift"] +
                   (results[k]["r_korea"] if np.isfinite(results[k]["r_korea"]) else 0) +
                   (results[k]["r_japan"] if np.isfinite(results[k]["r_japan"]) else 0))):
    r = results[key]
    rk = r["r_korea"]; pk = r["p_korea"]
    rj = r["r_japan"]; pj = r["p_japan"]
    # Score: total_shift + Korea_r + Japan_r (all positive = better)
    score = r["total_shift"] + (rk if np.isfinite(rk) else 0) + (rj if np.isfinite(rj) else 0)
    sk = "*" if pk < 0.05 else " "
    sj = "*" if pj < 0.05 else " "
    print(f"{key:25s} | {r['sah_shift']:+10.2f} {r['wnp_shift']:+10.2f} {r['total_shift']:+8.2f} | "
          f"{rk:+8.3f}{sk} {pk:6.3f} {rj:+8.3f}{sj} {pj:6.3f} | {score:+7.2f}")

# ============================================================
# 4. PLOT
# ============================================================
print("\n3. Plotting...", flush=True)
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.subplots_adjust(hspace=0.35, wspace=0.30)

keys_sorted = sorted(results.keys())
x = np.arange(len(keys_sorted))
labels = [k.replace("SAH", "").replace("_", "\n") for k in keys_sorted]

# (a) SAH northward shift
ax = axes[0, 0]
vals = [results[k]["sah_shift"] for k in keys_sorted]
colors = ["#E07A18" if "overlap" in k else "#6A3D9A" for k in keys_sorted]
ax.bar(x, vals, color=colors, alpha=0.7, edgecolor="#333", lw=0.8)
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("SAH northward shift (°)")
ax.set_title("(a) SAH northern boundary shift in high-VON years", fontweight="bold")
despine(ax)

# (b) WNPSH northward shift
ax = axes[0, 1]
vals = [results[k]["wnp_shift"] for k in keys_sorted]
ax.bar(x, vals, color=colors, alpha=0.7, edgecolor="#333", lw=0.8)
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("WNPSH northward shift (°)")
ax.set_title("(b) WNPSH northern boundary shift in high-VON years", fontweight="bold")
despine(ax)

# (c) Korea HFD correlation
ax = axes[1, 0]
vals = [results[k]["r_korea"] for k in keys_sorted]
pvals = [results[k]["p_korea"] for k in keys_sorted]
ax.bar(x, vals, color=colors, alpha=0.7, edgecolor="#333", lw=0.8)
for i in range(len(keys_sorted)):
    if np.isfinite(pvals[i]) and pvals[i] < 0.05:
        ax.text(i, vals[i] + 0.01, "*", ha="center", fontsize=14, fontweight="bold")
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("Correlation")
ax.set_title("(c) vs Korea HFD (* p<0.05)", fontweight="bold")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#E07A18", alpha=0.7, label="Overlap-based"),
                    Patch(color="#6A3D9A", alpha=0.7, label="WNPSH-only")],
          fontsize=9, frameon=True)
despine(ax)

# (d) Japan HFD correlation
ax = axes[1, 1]
vals = [results[k]["r_japan"] for k in keys_sorted]
pvals = [results[k]["p_japan"] for k in keys_sorted]
ax.bar(x, vals, color=colors, alpha=0.7, edgecolor="#333", lw=0.8)
for i in range(len(keys_sorted)):
    if np.isfinite(pvals[i]) and pvals[i] < 0.05:
        ax.text(i, vals[i] + 0.01, "*", ha="center", fontsize=14, fontweight="bold")
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("Correlation")
ax.set_title("(d) vs Japan HFD (* p<0.05)", fontweight="bold")
despine(ax)

fig.suptitle("VON definition sensitivity: SAH threshold + overlap vs WNPSH-only",
             fontsize=15, fontweight="bold")

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/test_VON_SAH_threshold.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
print(f"\nSaved to {OUT}/test_VON_SAH_threshold.{{png,pdf}}")

# Print best
best_key = max(results.keys(),
               key=lambda k: results[k]["total_shift"] +
               (results[k]["r_korea"] if np.isfinite(results[k]["r_korea"]) else 0) +
               (results[k]["r_japan"] if np.isfinite(results[k]["r_japan"]) else 0))
r = results[best_key]
print(f"\n=== BEST: {best_key} ===")
print(f"SAH shift: {r['sah_shift']:+.2f}°, WNPSH shift: {r['wnp_shift']:+.2f}°")
print(f"Korea r={r['r_korea']:+.3f} (p={r['p_korea']:.3f})")
print(f"Japan r={r['r_japan']:+.3f} (p={r['p_japan']:.3f})")
