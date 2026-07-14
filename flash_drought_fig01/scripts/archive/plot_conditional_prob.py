#!/usr/bin/env python3
"""Conditional probability: VON/VOE → HFD.
(a) VON presence → long-lived HFD probability (Korea, Japan)
(b) VOE presence → long-lived HFD probability (SE China)
(c) Combined bar chart: P(long HFD | VON/VOE high) vs P(long HFD | VON/VOE low)
Style: Fig1 exact.
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np, pandas as pd, xarray as xr
from scipy import stats
from scipy.stats import chi2_contingency, fisher_exact
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fig_style_refined import *
import warnings; warnings.filterwarnings("ignore")

apply_style()
plt.rcParams.update({
    "font.size": 14, "axes.labelsize": 14, "axes.titlesize": 15,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14,
})

G = 9.80665
YEAR0, YEAR1 = 1982, 2024
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
HFD_FILE = BASE + "/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc"
OUTD = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
QUALITY_OUT = OUTD + "/FINAL_QUALITY"
SAH_TH, WNP_TH = 12520, 5880
VON_W, VON_E = 115, 145

HFD_R = {
    "SE China": {"lat": slice(22, 32), "lon": slice(105, 122)},
    "Korea":    {"lat": slice(33, 38), "lon": slice(125, 130)},
    "Japan":    {"lat": slice(30, 40), "lon": slice(130, 142)},
}


def roll_lon(da):
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da.sel(longitude=slice(-80, 180))


def find_bnd(z_field, thresh, lats, lons, lat_s, lat_n, side):
    lat_mask = (lats <= lat_n) & (lats >= lat_s)
    r = z_field[lat_mask]
    mk = r >= thresh
    if not mk.any(): return np.nan
    bnds = []
    for ri in range(mk.shape[0]):
        row = mk[ri]
        if row.any():
            if side == "east": bnds.append(lons[np.where(row)[0][-1]])
            else: bnds.append(lons[np.where(row)[0][0]])
    return np.mean(bnds) if bnds else np.nan


def compute_event_durations(act):
    d = np.diff(np.concatenate(([0], act.astype(int), [0])))
    starts = np.where(d == 1)[0]; ends = np.where(d == -1)[0]
    return ends - starts


def main():
    years = np.arange(YEAR0, YEAR1 + 1)

    # ---- Pentad-level VON, VOE ----
    print("Computing pentad VON/VOE...", flush=True)
    all_dates, all_von, all_voe = [], [], []
    for year in years:
        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        data = roll_lon(ds["z"].sel(level=[200, 500], latitude=slice(80, 5),
                                     time=slice(f"{year}-07-01", f"{year}-08-31")).load())
        ds.close()
        lats_d = data.latitude.values; lons_d = data.longitude.values
        td = pd.to_datetime(data.time.values)
        ps = pd.Timestamp(f"{year}-07-01")
        while ps <= pd.Timestamp(f"{year}-08-26"):
            pe = ps + pd.Timedelta(days=4)
            m = (td >= ps) & (td <= pe)
            if m.sum() == 0: ps += pd.Timedelta(days=5); continue
            p = data.isel(time=m).mean("time")
            z2 = (p.sel(level=200) / G).values; z5 = (p.sel(level=500) / G).values
            # VON
            lm = (lons_d >= VON_W) & (lons_d <= VON_E)
            ov = (z2[:, lm] >= SAH_TH) & (z5[:, lm] >= WNP_TH)
            von_val = np.nan
            if ov.any():
                ra = ov.any(axis=1); ni = np.where(ra)[0]
                if len(ni) > 0: von_val = lats_d[ni[0]]
            # VOE
            sah_e = find_bnd(z2, SAH_TH, lats_d, lons_d, 30, 40, "east")
            wnp_w = find_bnd(z5, WNP_TH, lats_d, lons_d, 30, 40, "west")
            voe_val = sah_e - wnp_w if np.isfinite(sah_e) and np.isfinite(wnp_w) else np.nan

            all_dates.append(ps); all_von.append(von_val); all_voe.append(voe_val)
            ps += pd.Timedelta(days=5)

    all_dates = np.array(all_dates)
    all_von = np.array(all_von)
    all_voe = np.array(all_voe)
    n_pent = len(all_dates)

    # ---- HFD pentad-level per region ----
    print("Loading HFD...", flush=True)
    ds = xr.open_dataset(HFD_FILE)
    hfd = ds["HFD"].sel(time=slice(f"{YEAR0}", f"{YEAR1}")).load(); ds.close()
    times = pd.to_datetime(hfd.time.values)
    ja = (times.month >= 7) & (times.month <= 8)
    hfd_ja = hfd.isel(time=ja); ja_times = times[ja]

    # For each region, compute per-year: short/long HFD frequency
    hfd_short_ann, hfd_long_ann, hfd_total_ann = {}, {}, {}
    for rn, bx in HFD_R.items():
        h = hfd_ja.sel(lat=bx["lat"], lon=bx["lon"])
        ny, nx = len(h.lat), len(h.lon)
        sl, ll, tl = [], [], []
        for yr in years:
            arr = h.isel(time=ja_times.year == yr).values
            act = arr > 0.5
            ns, nl, nt = 0, 0, 0
            for j in range(ny):
                for i in range(nx):
                    durs = compute_event_durations(act[:, j, i])
                    if len(durs) == 0: continue
                    nt += len(durs); ns += np.sum(durs <= 3); nl += np.sum(durs >= 4)
            g = ny * nx
            sl.append(ns / g); ll.append(nl / g); tl.append(nt / g)
        hfd_short_ann[rn] = np.array(sl)
        hfd_long_ann[rn] = np.array(ll)
        hfd_total_ann[rn] = np.array(tl)

    # ---- Annual VON/VOE frequency ----
    von_freq_ann = np.array([np.sum((np.array([d.year for d in all_dates]) == yr) &
                                     (all_von >= 33)) for yr in years], dtype=float)
    voe_q67 = np.nanpercentile(all_voe[np.isfinite(all_voe)], 67)
    voe_freq_ann = np.array([np.sum((np.array([d.year for d in all_dates]) == yr) &
                                     (all_voe >= voe_q67)) for yr in years], dtype=float)

    # ---- Conditional probability ----
    print("Computing conditional probabilities...", flush=True)

    # Split years into high/low VON and VOE
    von_med = np.median(von_freq_ann)
    voe_med = np.median(voe_freq_ann)

    results = []

    for idx_name, idx_ann, regions in [
        ("VON", von_freq_ann, ["Korea", "Japan"]),
        ("VOE", voe_freq_ann, ["SE China"]),
    ]:
        hi_yrs = years[idx_ann > np.percentile(idx_ann, 67)]
        lo_yrs = years[idx_ann <= np.percentile(idx_ann, 33)]

        for rn in regions:
            long_hi = np.mean(hfd_long_ann[rn][np.isin(years, hi_yrs)])
            long_lo = np.mean(hfd_long_ann[rn][np.isin(years, lo_yrs)])
            short_hi = np.mean(hfd_short_ann[rn][np.isin(years, hi_yrs)])
            short_lo = np.mean(hfd_short_ann[rn][np.isin(years, lo_yrs)])
            total_hi = np.mean(hfd_total_ann[rn][np.isin(years, hi_yrs)])
            total_lo = np.mean(hfd_total_ann[rn][np.isin(years, lo_yrs)])

            # Ratio
            ratio_long = long_hi / max(long_lo, 1e-10)
            ratio_short = short_hi / max(short_lo, 1e-10)

            # Mann-Whitney
            _, p_long = stats.mannwhitneyu(
                hfd_long_ann[rn][np.isin(years, hi_yrs)],
                hfd_long_ann[rn][np.isin(years, lo_yrs)],
                alternative="two-sided")
            _, p_short = stats.mannwhitneyu(
                hfd_short_ann[rn][np.isin(years, hi_yrs)],
                hfd_short_ann[rn][np.isin(years, lo_yrs)],
                alternative="two-sided")

            results.append({
                "idx": idx_name, "region": rn,
                "long_hi": long_hi, "long_lo": long_lo, "ratio_long": ratio_long, "p_long": p_long,
                "short_hi": short_hi, "short_lo": short_lo, "ratio_short": ratio_short, "p_short": p_short,
                "n_hi": len(hi_yrs), "n_lo": len(lo_yrs),
            })
            print(f"  {idx_name} → {rn}: long ratio={ratio_long:.2f}x (p={p_long:.4f}), "
                  f"short ratio={ratio_short:.2f}x (p={p_short:.4f})")

    # ---- PLOT ----
    print("Plotting...", flush=True)
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.92, bottom=0.10, wspace=0.30)

    # (a) VON → Korea HFD
    ax = axes[0]
    r = [x for x in results if x["idx"] == "VON" and x["region"] == "Korea"][0]
    x_pos = [0, 1, 3, 4]
    vals = [r["short_lo"], r["short_hi"], r["long_lo"], r["long_hi"]]
    colors = ["#90CAF9", "#1565C0", "#FFCDD2", "#C62828"]
    bars = ax.bar(x_pos, vals, color=colors, edgecolor="k", linewidth=0.5, width=0.8)
    ax.text(0.5, max(r["short_lo"], r["short_hi"]) * 1.08,
            f'{r["ratio_short"]:.1f}x\n(p={r["p_short"]:.3f})',
            ha="center", fontsize=12, fontweight="bold")
    ax.text(3.5, max(r["long_lo"], r["long_hi"]) * 1.08,
            f'{r["ratio_long"]:.1f}x\n(p={r["p_long"]:.3f})',
            ha="center", fontsize=12, fontweight="bold", color="#C62828")
    ax.set_xticks([0.5, 3.5])
    ax.set_xticklabels(["Short-lived\n(\u22643 pent.)", "Long-lived\n(\u22654 pent.)"])
    ax.set_ylabel("HFD frequency (events/grid)")
    ax.set_title("(a) VON \u2192 Korea HFD", loc="left", fontweight="bold", pad=5)
    ax.legend([bars[0], bars[1]], [f'Low VON (n={r["n_lo"]})', f'High VON (n={r["n_hi"]})'],
              frameon=False, fontsize=12, loc="upper left")
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # (b) VON → Japan HFD
    ax = axes[1]
    r = [x for x in results if x["idx"] == "VON" and x["region"] == "Japan"][0]
    vals = [r["short_lo"], r["short_hi"], r["long_lo"], r["long_hi"]]
    bars = ax.bar(x_pos, vals, color=colors, edgecolor="k", linewidth=0.5, width=0.8)
    ax.text(0.5, max(r["short_lo"], r["short_hi"]) * 1.08,
            f'{r["ratio_short"]:.1f}x\n(p={r["p_short"]:.3f})',
            ha="center", fontsize=12, fontweight="bold")
    ax.text(3.5, max(r["long_lo"], r["long_hi"]) * 1.08,
            f'{r["ratio_long"]:.1f}x\n(p={r["p_long"]:.3f})',
            ha="center", fontsize=12, fontweight="bold", color="#C62828")
    ax.set_xticks([0.5, 3.5])
    ax.set_xticklabels(["Short-lived\n(\u22643 pent.)", "Long-lived\n(\u22654 pent.)"])
    ax.set_ylabel("HFD frequency (events/grid)")
    ax.set_title("(b) VON \u2192 Japan HFD", loc="left", fontweight="bold", pad=5)
    ax.legend([bars[0], bars[1]], [f'Low VON (n={r["n_lo"]})', f'High VON (n={r["n_hi"]})'],
              frameon=False, fontsize=12, loc="upper left")
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # (c) VOE → SE China HFD
    ax = axes[2]
    r = [x for x in results if x["idx"] == "VOE" and x["region"] == "SE China"][0]
    colors_voe = ["#FFCDD2", C_SE, "#FFCDD2", C_SE]
    vals = [r["short_lo"], r["short_hi"], r["long_lo"], r["long_hi"]]
    bars = ax.bar(x_pos, vals, color=colors_voe, edgecolor="k", linewidth=0.5, width=0.8)
    ax.text(0.5, max(r["short_lo"], r["short_hi"]) * 1.08,
            f'{r["ratio_short"]:.1f}x\n(p={r["p_short"]:.3f})',
            ha="center", fontsize=12, fontweight="bold")
    ax.text(3.5, max(r["long_lo"], r["long_hi"]) * 1.08,
            f'{r["ratio_long"]:.1f}x\n(p={r["p_long"]:.3f})',
            ha="center", fontsize=12, fontweight="bold", color=C_SE)
    ax.set_xticks([0.5, 3.5])
    ax.set_xticklabels(["Short-lived\n(\u22643 pent.)", "Long-lived\n(\u22654 pent.)"])
    ax.set_ylabel("HFD frequency (events/grid)")
    ax.set_title("(c) VOE \u2192 SE China HFD", loc="left", fontweight="bold", pad=5)
    ax.legend([bars[0], bars[1]], [f'Low VOE (n={r["n_lo"]})', f'High VOE (n={r["n_hi"]})'],
              frameon=False, fontsize=12, loc="upper left")
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    for ext in ["png", "pdf"]:
        p = f"{QUALITY_OUT}/Fig_conditional_probability.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
