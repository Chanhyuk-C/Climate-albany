#!/usr/bin/env python3
"""CMIP6 CanESM5 Large Ensemble: ZE/ME future projection figure.
ZE = SAH east - WNPSH west (30-40N) → zonal overlap extent
ME = northernmost overlap latitude (115-145E) → meridional overlap extent
Historical (1982-2014) vs SSP126/245/370/585 (2070-2100)
+ Z250 fallback for mylee 26-model historical validation
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np, xarray as xr, pandas as pd
from scipy import stats
from glob import glob
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from fig_style_refined import apply_style, despine
import warnings; warnings.filterwarnings("ignore")

apply_style()
plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "axes.titlesize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12})

MMLEA = "/data2/minseok7kim/CMIP6_MMLEA"
OUT = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
# CanESM5 thresholds — SAH matches ERA5, WNPSH adjusted for model cold bias
SAH_TH = 12520  # Z200 (same as ERA5, CanESM5 hist SAH_e=106.9 ~ ERA5 108)
WNP_TH = 5850   # Z500 (ERA5: 5880, CanESM5 cold bias ~15gpm)
# ERA5 reference (from our Fig8 analysis, 1982-2024 mean)
ERA5_REF = {"ze": -24.5, "me": 34.1, "sah_e": 108.0, "wnp_w": 132.7,
            "sah_n": 34.1, "wnp_n": None}

def find_bnd(z2d, thresh, lats, lons, lat_s, lat_n, side, lon_w, lon_e):
    lat_m = (lats >= lat_s) & (lats <= lat_n)
    lon_m = (lons >= lon_w) & (lons <= lon_e)
    sub = z2d[np.ix_(lat_m, lon_m)]; ll = lons[lon_m]
    mk = sub >= thresh
    if not mk.any(): return np.nan
    bnds = []
    for ri in range(mk.shape[0]):
        row = mk[ri]
        if row.any():
            bnds.append(ll[np.where(row)[0][-1]] if side == "east" else ll[np.where(row)[0][0]])
    return np.mean(bnds) if bnds else np.nan

def find_north(z2d, thresh, lats, lons, lon_w, lon_e):
    lon_m = (lons >= lon_w) & (lons <= lon_e)
    mk = z2d[:, lon_m] >= thresh
    if not mk.any(): return np.nan
    idx = np.where(mk.any(axis=1))[0]
    return np.max(lats[idx]) if len(idx) > 0 else np.nan

def process_canesm5(f, y0, y1):
    ds = xr.open_dataset(f)
    lats = ds.lat.values; lons_raw = ds.lon.values
    lons = ((lons_raw + 180) % 360) - 180
    sort_idx = np.argsort(lons); lons = lons[sort_idx]

    times = ds.time.values
    try:
        t_year = pd.to_datetime(times).year
        t_month = pd.to_datetime(times).month
    except Exception:
        t_year = np.array([tt.year for tt in times])
        t_month = np.array([tt.month for tt in times])

    mask = (t_year >= y0) & (t_year <= y1) & (t_month >= 7) & (t_month <= 8)
    if mask.sum() == 0:
        ds.close(); return None

    z200 = ds.zg.sel(plev=20000).isel(time=mask).mean("time").values[:, sort_idx]
    z500 = ds.zg.sel(plev=50000).isel(time=mask).mean("time").values[:, sort_idx]
    ds.close()

    sah_e = find_bnd(z200, SAH_TH, lats, lons, 30, 40, "east", 40, 160)
    wnp_w = find_bnd(z500, WNP_TH, lats, lons, 30, 40, "west", 90, 160)
    wnp_n = find_north(z500, WNP_TH, lats, lons, 115, 145)
    sah_n = find_north(z200, SAH_TH, lats, lons, 115, 145)

    # ZE = SAH east - WNPSH west (positive = overlap)
    ze = sah_e - wnp_w if np.isfinite(sah_e) and np.isfinite(wnp_w) else np.nan
    # ME = northernmost overlap (SAH AND WNPSH both present)
    lon_m = (lons >= 115) & (lons <= 145)
    ov = (z200[:, lon_m] >= SAH_TH) & (z500[:, lon_m] >= WNP_TH)
    me = np.nan
    if ov.any():
        idx = np.where(ov.any(axis=1))[0]
        if len(idx) > 0: me = np.max(lats[idx])

    return {"sah_e": sah_e, "wnp_w": wnp_w, "sah_n": sah_n, "wnp_n": wnp_n,
            "ze": ze, "me": me}


# ================================================================
# Process CanESM5
# ================================================================
can_base = f"{MMLEA}/CanESM5/monthly/01.3.raw_nc"

scenarios = {
    "Historical\n(1982-2014)": (sorted(glob(f"{can_base}/zg_*historical*.nc")), 1982, 2014),
    "SSP1-2.6\n(2070-2100)":  (sorted(glob(f"{can_base}/zg_*ssp126*.nc")), 2070, 2100),
    "SSP2-4.5\n(2070-2100)":  (sorted(glob(f"{can_base}/zg_*ssp245*.nc")), 2070, 2100),
    "SSP3-7.0\n(2070-2100)":  (sorted(glob(f"{can_base}/zg_*ssp370*.nc")), 2070, 2100),
    "SSP5-8.5\n(2070-2100)":  (sorted(glob(f"{can_base}/zg_*ssp585*.nc")), 2070, 2100),
}

all_res = {}
for scen_label, (files, y0, y1) in scenarios.items():
    short = scen_label.split("\n")[0]
    print(f"\n{short}: {len(files)} files, {y0}-{y1}", flush=True)
    res_list = []
    for fi, f in enumerate(files):
        r = process_canesm5(f, y0, y1)
        if r: res_list.append(r)
        if (fi+1) % 10 == 0: print(f"  {fi+1}/{len(files)}", flush=True)
    all_res[scen_label] = res_list
    if res_list:
        ze_arr = np.array([r["ze"] for r in res_list])
        me_arr = np.array([r["me"] for r in res_list])
        print(f"  n={len(res_list)}: ZE={np.nanmean(ze_arr):.1f}, ME={np.nanmean(me_arr):.1f}N")

# ================================================================
# Print summary
# ================================================================
print("\n" + "=" * 80)
print("CanESM5 ZE/ME Summary")
print("=" * 80)
print(f"{'Scenario':<20s} {'n':>4s} {'ZE(deglon)':>12s} {'ME(degN)':>12s} {'SAH_e':>10s} {'WNP_w':>10s}")
for scen_label in scenarios:
    short = scen_label.split("\n")[0]
    res = all_res[scen_label]
    if not res: continue
    ze = np.array([r["ze"] for r in res]); ze = ze[np.isfinite(ze)]
    me = np.array([r["me"] for r in res]); me = me[np.isfinite(me)]
    se = np.array([r["sah_e"] for r in res]); se = se[np.isfinite(se)]
    ww = np.array([r["wnp_w"] for r in res]); ww = ww[np.isfinite(ww)]
    print(f"  {short:<18s} {len(res):>4d} {np.mean(ze):>+10.1f}   {np.mean(me):>10.1f} "
          f"{np.mean(se):>10.1f} {np.mean(ww):>10.1f}")
print(f"  {'ERA5 obs':<18s} {'':>4s} {ERA5_REF['ze']:>+10.1f}   {ERA5_REF['me']:>10.1f} "
      f"{ERA5_REF['sah_e']:>10.1f} {ERA5_REF['wnp_w']:>10.1f}")

# ================================================================
# FIGURE
# ================================================================
print("\nPlotting...", flush=True)

scen_order = list(scenarios.keys())
scen_colors = {"Historical\n(1982-2014)": "#555555",
               "SSP1-2.6\n(2070-2100)": "#2196F3",
               "SSP2-4.5\n(2070-2100)": "#FF9800",
               "SSP3-7.0\n(2070-2100)": "#E53935",
               "SSP5-8.5\n(2070-2100)": "#880E4F"}

fig, axes = plt.subplots(2, 3, figsize=(22, 13))
fig.subplots_adjust(left=0.06, right=0.97, top=0.94, bottom=0.08,
                    hspace=0.38, wspace=0.30)

# Helper: box+jitter plot
rng = np.random.default_rng(42)

def boxjitter(ax, data_dict, ylabel, title, era5_val=None, panel_letter=""):
    positions = np.arange(len(scen_order))
    for i, scen in enumerate(scen_order):
        vals = np.array([r for r in data_dict.get(scen, []) if np.isfinite(r)])
        if len(vals) == 0: continue
        col = scen_colors[scen]
        bp = ax.boxplot([vals], positions=[i], widths=0.55, patch_artist=True,
                        showfliers=False, medianprops=dict(color="k", lw=1.5),
                        whiskerprops=dict(lw=0.9), capprops=dict(lw=0.9))
        bp["boxes"][0].set(facecolor=col, alpha=0.4, edgecolor=col, lw=1.2)
        jit = rng.normal(0, 0.08, len(vals))
        ax.scatter(np.full(len(vals), i) + jit, vals, s=12, color=col,
                   alpha=0.5, edgecolor="none", zorder=3)
    if era5_val is not None and np.isfinite(era5_val):
        ax.axhline(era5_val, color="#E65100", lw=2.0, ls="--", alpha=0.8,
                   label=f"ERA5 obs ({era5_val:.1f})", zorder=5)
        ax.legend(loc="best", frameon=True, edgecolor="#ccc", fontsize=11)
    ax.set_xticks(positions)
    ax.set_xticklabels([s.split("\n")[0] for s in scen_order], fontsize=12)
    ax.set_ylabel(ylabel)
    ax.set_title(f"({panel_letter}) {title}", loc="left", fontweight="bold", pad=5)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

# (a) ZE = SAH east - WNPSH west
ze_data = {s: [r["ze"] for r in all_res[s]] for s in scen_order}
boxjitter(axes[0,0], ze_data, u"ZE: SAH east \u2212 WNPSH west (\u00b0lon)",
          "Zonal overlap extent (ZE)", ERA5_REF["ze"], "a")
axes[0,0].axhline(0, color="k", lw=0.8, alpha=0.5)

# (b) ME = northernmost overlap
me_data = {s: [r["me"] for r in all_res[s]] for s in scen_order}
boxjitter(axes[0,1], me_data, u"ME: overlap northernmost (\u00b0N)",
          "Meridional overlap extent (ME)", ERA5_REF["me"], "b")

# (c) SAH east boundary
sah_e_data = {s: [r["sah_e"] for r in all_res[s]] for s in scen_order}
boxjitter(axes[0,2], sah_e_data, u"SAH east boundary (\u00b0E)",
          "SAH eastward extension (Z200)", ERA5_REF["sah_e"], "c")

# (d) WNPSH west boundary
wnp_w_data = {s: [r["wnp_w"] for r in all_res[s]] for s in scen_order}
boxjitter(axes[1,0], wnp_w_data, u"WNPSH west boundary (\u00b0E)",
          "WNPSH westward extension (Z500)", ERA5_REF["wnp_w"], "d")

# (e) WNPSH north (115-145E)
wnp_n_data = {s: [r["wnp_n"] for r in all_res[s]] for s in scen_order}
boxjitter(axes[1,1], wnp_n_data, u"WNPSH north (\u00b0N, 115\u2013145\u00b0E)",
          "WNPSH northward extension (Z500)", None, "e")

# (f) Delta summary bar chart
ax = axes[1, 2]
hist_res = all_res[scen_order[0]]
hist_ze = np.nanmean([r["ze"] for r in hist_res])
hist_me = np.nanmean([r["me"] for r in hist_res])
hist_sah_e = np.nanmean([r["sah_e"] for r in hist_res])
hist_wnp_w = np.nanmean([r["wnp_w"] for r in hist_res])

metrics = ["ZE", "ME", "SAH east", "WNPSH west"]
x_pos = np.arange(len(metrics))
width = 0.18

for si, scen in enumerate(scen_order[1:]):
    res = all_res[scen]
    if not res: continue
    col = scen_colors[scen]
    dze = np.nanmean([r["ze"] for r in res]) - hist_ze
    dme = np.nanmean([r["me"] for r in res]) - hist_me
    dsah = np.nanmean([r["sah_e"] for r in res]) - hist_sah_e
    dwnp = np.nanmean([r["wnp_w"] for r in res]) - hist_wnp_w
    deltas = [dze, dme, dsah, dwnp]
    ax.bar(x_pos + si * width - 1.5 * width, deltas, width * 0.9,
           color=col, alpha=0.7, edgecolor=col, linewidth=0.5,
           label=scen.split("\n")[0])

ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x_pos)
ax.set_xticklabels(metrics, fontsize=12)
ax.set_ylabel(u"Change from Historical (\u00b0)")
ax.set_title("(f) SSP \u2212 Historical changes", loc="left", fontweight="bold", pad=5)
ax.legend(loc="upper left", frameon=True, edgecolor="#ccc", fontsize=10, ncol=2)
ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
despine(ax)

fig.suptitle("CanESM5 Large Ensemble: SAH\u2013WNPSH overlap under future warming (JA)",
             fontsize=17, fontweight="bold")

for ext in ["png", "pdf"]:
    p = f"{OUT}/Fig_CMIP6_ZE_ME_Future.{ext}"
    fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    print(f"Saved: {p}")
plt.close(fig)
print("Done.")
