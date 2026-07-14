#!/usr/bin/env python3
"""Fig3 redesign: VOE/VON and HFD — publication style.
(a) Map: overlap climatology + VOE/VON definition
(b) Time series: VOE + SE China HFD (dual axis, 5yr mean)
(c) Time series: VON + Korea/Japan HFD (dual axis, 5yr mean)
(d) Bar: Short vs Long HFD for VOE high/low and VON high/low
(e) Scatter: VOE vs VON (independence) with year coloring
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
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import *
import warnings; warnings.filterwarnings("ignore")

apply_style()
plt.rcParams.update({
    "font.size": 14, "axes.labelsize": 14, "axes.titlesize": 15,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14,
})

G = 9.80665; YEAR0 = 1982; YEAR1 = 2024
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
HFD_FILE = BASE + "/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc"
OUTD = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
SAH_TH = 12520; WNP_TH = 5880
years = np.arange(YEAR0, YEAR1 + 1)

HFD_R = {"SE China": {"lat": slice(22, 32), "lon": slice(105, 122)},
         "Korea": {"lat": slice(33, 38), "lon": slice(125, 130)},
         "Japan": {"lat": slice(30, 40), "lon": slice(130, 142)}}

BOXES_MAP = {
    "SE China": ([105, 122], [22, 32], C_SE),
    "Korea": ([125, 130], [33, 38], C_KR),
    "Japan": ([130, 142], [30, 40], C_JP),
}


def roll_lon(da):
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da.sel(longitude=slice(-40, 180))

def detrend(yr, v):
    m = np.isfinite(v);
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)

def weighted_frac(mask, lats):
    w = np.cos(np.deg2rad(lats))
    return float(np.sum(mask * w[:, None]) / np.sum(w[:, None] * np.ones_like(mask))) * 100

def compute_event_durations(act):
    d = np.diff(np.concatenate(([0], act.astype(int), [0])))
    return np.where(d == -1)[0] - np.where(d == 1)[0]


def main():
    # ---- Compute VOE/VON + overlap climatology ----
    print("Computing VOE/VON + climatology...", flush=True)
    voe_ann, von_ann = [], []
    ov_sum = None; ov_cnt = 0

    for year in years:
        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        data = roll_lon(ds["z"].sel(level=[200, 500], latitude=slice(60, 10),
                                     time=slice(f"{year}-07-01", f"{year}-08-31")).load())
        ds.close()
        ld = data.latitude.values; lo = data.longitude.values
        td = pd.to_datetime(data.time.values)
        yr_voe, yr_von = [], []
        ps = pd.Timestamp(f"{year}-07-01")
        while ps <= pd.Timestamp(f"{year}-08-26"):
            pe = ps + pd.Timedelta(days=4)
            m = (td >= ps) & (td <= pe)
            if m.sum() == 0: ps += pd.Timedelta(days=5); continue
            p = data.isel(time=m).mean("time")
            z2 = (p.sel(level=200) / G).values; z5 = (p.sel(level=500) / G).values
            overlap = (z2 >= SAH_TH) & (z5 >= WNP_TH)
            if ov_sum is None: ov_sum = np.zeros_like(overlap, dtype=float)
            ov_sum += overlap.astype(float); ov_cnt += 1
            # VOE
            lm_s = (ld >= 15) & (ld <= 33); lm_lon = (lo >= 105) & (lo <= 145)
            yr_voe.append(weighted_frac(overlap[np.ix_(lm_s, lm_lon)], ld[lm_s]))
            # VON
            lm_von = (lo >= 115) & (lo <= 145)
            ov_von = overlap[:, lm_von]
            if ov_von.any():
                ra = ov_von.any(axis=1); ni = np.where(ra)[0]
                yr_von.append(ld[ni[0]] if len(ni) > 0 else np.nan)
            else:
                yr_von.append(np.nan)
            ps += pd.Timedelta(days=5)
        voe_ann.append(np.nanmean(yr_voe))
        valid = [v for v in yr_von if np.isfinite(v)]
        von_ann.append(np.nanmean(yr_von) if valid else np.nan)
    voe_ann = np.array(voe_ann); von_ann = np.array(von_ann)
    ov_clim = ov_sum / ov_cnt * 100  # frequency %

    # ---- HFD ----
    print("Loading HFD...", flush=True)
    ds = xr.open_dataset(HFD_FILE)
    hfd = ds["HFD"].sel(time=slice(f"{YEAR0}", f"{YEAR1}")).load(); ds.close()
    times = pd.to_datetime(hfd.time.values); ja = (times.month >= 7) & (times.month <= 8)
    hfd_ja = hfd.isel(time=ja); ja_t = times[ja]
    hfd_total, hfd_short, hfd_long = {}, {}, {}
    for rn, bx in HFD_R.items():
        h = hfd_ja.sel(lat=bx["lat"], lon=bx["lon"])
        hny, hnx = len(h.lat), len(h.lon)
        tl, sl, ll = [], [], []
        for yr in years:
            arr = h.isel(time=ja_t.year == yr).values; act = arr > 0.5
            nt2, ns, nl = 0, 0, 0
            for j in range(hny):
                for i in range(hnx):
                    durs = compute_event_durations(act[:, j, i])
                    if len(durs) == 0: continue
                    nt2 += len(durs); ns += np.sum(durs <= 3); nl += np.sum(durs >= 4)
            g = hny * hnx
            tl.append(nt2/g); sl.append(ns/g); ll.append(nl/g)
        hfd_total[rn] = np.array(tl); hfd_short[rn] = np.array(sl); hfd_long[rn] = np.array(ll)

    # ---- EOF2 PC ----
    print("Computing EOF2 PC...", flush=True)
    Z500_FILE = BASE + "/004.Teleconnection/data/ERA5-z500_pentad_19802025.nc"
    ds = xr.open_dataset(Z500_FILE)
    z = (ds.z.sel(time=slice(f"{YEAR0}", f"{YEAR1}"), lat=slice(15, 60), lon=slice(90, 150)) / G).load()
    ds.close()
    t_eof = pd.to_datetime(z.time.values); ja_eof = (t_eof.month >= 7) & (t_eof.month <= 8)
    ann_z = z.isel(time=ja_eof).groupby("time.year").mean("time").sel(year=slice(YEAR0, YEAR1))
    lats_e, lons_e = ann_z.lat.values, ann_z.lon.values
    ny_e, nx_e = len(lats_e), len(lons_e)
    x_e = ann_z.values.astype(float); clim_e = np.nanmean(x_e, axis=0); anom_e = x_e - clim_e
    for j in range(ny_e):
        for i in range(nx_e):
            y = anom_e[:, j, i]; m = np.isfinite(y)
            if m.sum() >= 3:
                sl, ic, *_ = stats.linregress(years[m], y[m])
                anom_e[m, j, i] = y[m] - (sl * years[m] + ic)
    flat_e = anom_e.reshape(len(years), ny_e * nx_e)
    valid_e = np.isfinite(flat_e).all(axis=0)
    w_e = np.sqrt(np.cos(np.deg2rad(lats_e)))[:, None] * np.ones((ny_e, nx_e))
    xw_e = flat_e[:, valid_e] * w_e.reshape(ny_e * nx_e)[valid_e][None, :]
    xw_e -= xw_e.mean(axis=0, keepdims=True)
    u_e, s_e, vt_e = np.linalg.svd(xw_e, full_matrices=False)
    pc2 = u_e[:, 1] * s_e[1]; pc2 = (pc2 - pc2.mean()) / pc2.std(ddof=1)
    pat_e = np.full(ny_e * nx_e, np.nan)
    for idx in np.where(valid_e)[0]:
        sl, *_ = stats.linregress(pc2, flat_e[:, idx]); pat_e[idx] = sl
    pat_e = pat_e.reshape(ny_e, nx_e)
    anchor = pat_e[(lats_e >= 33) & (lats_e <= 43)][:, (lons_e >= 115) & (lons_e <= 145)]
    if np.nanmean(anchor) < 0: pc2 *= -1

    # ---- PLOT ----
    print("Plotting...", flush=True)
    fig = plt.figure(figsize=(17.8, 13.6))
    gs = fig.add_gridspec(3, 3, left=0.055, right=0.985, top=0.970, bottom=0.055,
                          hspace=0.38, wspace=0.15,
                          width_ratios=[1.1, 1.0, 0.65],
                          height_ratios=[1.0, 0.85, 0.85])

    # ================================================================
    # (a) Map: overlap climatology + VOE/VON domains
    # ================================================================
    ax = fig.add_subplot(gs[0, 0], projection=PROJ)
    ax.set_extent([85, 155, 12, 52], crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white", zorder=0)
    ax.coastlines("50m", linewidth=0.55, color="#333", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.28, edgecolor="#777", zorder=5)
    ax.set_xticks([90, 105, 120, 135, 150], crs=PROJ)
    ax.set_yticks([15, 25, 35, 45], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=14, length=3, width=0.65)

    # Overlap frequency
    cmap_ov = mcolors.LinearSegmentedColormap.from_list("ov",
        ["#ffffff", "#fff9c4", "#ffe082", "#ffb74d", "#ff8a65", "#e53935", "#b71c1c"])
    levels_ov = np.arange(0, 55, 5)
    cf = ax.contourf(lo, ld, ov_clim, levels=levels_ov, cmap=cmap_ov,
                     transform=PROJ, extend="max", zorder=2)

    # VOE domain (15-33N, 105-145E) — dashed box
    ax.add_patch(Rectangle((105, 15), 40, 18, fill=False, lw=2.5, ec=C_SE,
                            ls="--", transform=PROJ, zorder=8))
    ax.text(125, 17, "VOE domain", fontsize=13, ha="center", color=C_SE,
            fontweight="bold", transform=PROJ, zorder=9)

    # VON corridor (115-145E) — shaded band
    ax.axvspan(115, 145, alpha=0.08, color=C_KR, zorder=1)
    ax.plot([115, 115], [12, 52], color=C_KR, lw=1.5, ls=":", transform=PROJ, zorder=8)
    ax.plot([145, 145], [12, 52], color=C_KR, lw=1.5, ls=":", transform=PROJ, zorder=8)
    ax.text(130, 48, "VON\ncorridor", fontsize=12, ha="center", color=C_KR,
            fontweight="bold", transform=PROJ, zorder=9)

    # 33N line
    ax.plot([85, 155], [33, 33], color="#333", lw=1.5, ls="--", transform=PROJ, zorder=8)
    ax.text(87, 33.5, "33\u00b0N", fontsize=12, fontweight="bold", transform=PROJ, zorder=9)

    # Region boxes
    for nm, (lb, lt, cl) in BOXES_MAP.items():
        ax.add_patch(Rectangle((lb[0], lt[0]), lb[1]-lb[0], lt[1]-lt[0],
                                fill=False, lw=1.5, ec=cl, transform=PROJ, zorder=9))

    ax.set_title("(a) SAH\u2013WNPSH overlap climatology", loc="left",
                 fontweight="bold", pad=5)
    cax = inset_axes(ax, width="78%", height="3.5%", loc="lower center",
                     bbox_to_anchor=(0, -0.13, 1, 1),
                     bbox_transform=ax.transAxes, borderpad=0)
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", extend="max")
    cb.set_label("Overlap frequency (%)", fontsize=14, labelpad=1)
    cb.ax.tick_params(labelsize=14)

    # ================================================================
    # (b) VOE + SE China HFD time series
    # ================================================================
    ax = fig.add_subplot(gs[0, 1:])
    sm_voe = pd.Series(voe_ann, index=years).rolling(5, center=True, min_periods=2).mean()
    ax.bar(years, voe_ann, color=C_SE, alpha=0.25, width=0.8)
    ax.plot(sm_voe.index, sm_voe.values, color=C_SE, lw=3, label="VOE (5-yr)")
    ax.set_ylabel("VOE anomaly (%)", color=C_SE)
    ax.tick_params(axis="y", colors=C_SE)
    ax2 = ax.twinx()
    sm_hfd_se = pd.Series(hfd_long["SE China"], index=years).rolling(
        5, center=True, min_periods=2).mean()
    ax2.plot(years, hfd_long["SE China"], color=C_SE, lw=0.8, alpha=0.3)
    ax2.plot(sm_hfd_se.index, sm_hfd_se.values, color=C_SE, lw=2.5, ls="--",
             label="SE China long HFD")
    ax2.set_ylabel("Long HFD freq (events/grid)", color=C_SE)
    ax2.tick_params(axis="y", colors=C_SE)
    ax2.spines["top"].set_visible(False)
    r_voe, p_voe = stats.pearsonr(voe_ann[np.isfinite(voe_ann)],
                                    hfd_long["SE China"][np.isfinite(voe_ann)])
    ax.text(0.02, 0.95, f"r = {r_voe:+.2f}{sig_stars(p_voe)}", transform=ax.transAxes,
            fontsize=14, va="top", fontweight="bold", color=C_SE,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7,
                      boxstyle="round,pad=0.18"))
    ax.set_xlim(YEAR0 - 1, YEAR1 + 1)
    ax.set_title("(b) VOE and SE China long-lived HFD", loc="left",
                 fontweight="bold", pad=5)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # ================================================================
    # (c) VON + Korea/Japan HFD time series
    # ================================================================
    ax = fig.add_subplot(gs[1, :2])
    sm_von = pd.Series(von_ann, index=years).rolling(5, center=True, min_periods=2).mean()
    ax.bar(years, von_ann, color="#1B5E20", alpha=0.20, width=0.8)
    ax.plot(sm_von.index, sm_von.values, color="#1B5E20", lw=3, label="VON (5-yr)")
    ax.set_ylabel("VON (\u00b0N)", color="#1B5E20")
    ax.tick_params(axis="y", colors="#1B5E20")
    ax2 = ax.twinx()
    for rn, col, ls in [("Korea", C_KR, "--"), ("Japan", C_JP, "-.")]:
        sm = pd.Series(hfd_long[rn], index=years).rolling(
            5, center=True, min_periods=2).mean()
        ax2.plot(years, hfd_long[rn], color=col, lw=0.8, alpha=0.3)
        ax2.plot(sm.index, sm.values, color=col, lw=2.5, ls=ls, label=f"{rn} long HFD")
    ax2.set_ylabel("Long HFD freq", color=C_KR)
    ax2.tick_params(axis="y", colors=C_KR)
    ax2.spines["top"].set_visible(False)
    m_von = np.isfinite(von_ann)
    r_kr, _ = stats.pearsonr(von_ann[m_von], hfd_long["Korea"][m_von])
    r_jp, _ = stats.pearsonr(von_ann[m_von], hfd_long["Japan"][m_von])
    ax.text(0.02, 0.95, f"Korea r={r_kr:+.2f}, Japan r={r_jp:+.2f}",
            transform=ax.transAxes, fontsize=14, va="top", fontweight="bold",
            color="#1B5E20",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7,
                      boxstyle="round,pad=0.18"))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=False, fontsize=12, loc="lower right",
               ncol=3, handlelength=1.8)
    ax.set_xlim(YEAR0 - 1, YEAR1 + 1)
    ax.set_title("(c) VON and Korea/Japan long-lived HFD", loc="left",
                 fontweight="bold", pad=5)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # ================================================================
    # (d) VOE vs VON independence scatter
    # ================================================================
    ax = fig.add_subplot(gs[1, 2])
    voe_dt = detrend(years, voe_ann); von_dt = detrend(years, von_ann)
    m = np.isfinite(voe_dt) & np.isfinite(von_dt)
    r_vv, p_vv = stats.pearsonr(voe_dt[m], von_dt[m])
    sc = ax.scatter(voe_dt[m], von_dt[m], c=years[m], cmap="RdYlBu_r",
                    s=42, edgecolors="white", linewidth=0.5, vmin=YEAR0, vmax=YEAR1)
    ax.axhline(0, color="#bbb", lw=0.65); ax.axvline(0, color="#bbb", lw=0.65)
    ax.text(0.05, 0.95, f"r = {r_vv:+.2f}\n(independent)",
            transform=ax.transAxes, fontsize=14, va="top", fontweight="bold",
            color="#555",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7,
                      boxstyle="round,pad=0.18"))
    ax.set_xlabel("VOE (detrended)")
    ax.set_ylabel("VON (detrended)")
    ax.set_title("(d) VOE\u2013VON", loc="left", fontweight="bold", pad=5)
    ax.grid(axis="both", color="#D0D0D0", lw=0.35, alpha=0.5)
    despine(ax)
    cb2 = plt.colorbar(sc, ax=ax, orientation="vertical", pad=0.03, shrink=0.82)
    cb2.set_label("Year", fontsize=12); cb2.ax.tick_params(labelsize=11)
    cb2.outline.set_linewidth(0.45)

    # ================================================================
    # (e) Short vs Long bar — VOE tercile
    # (f) Short vs Long bar — VON tercile
    # ================================================================
    voe_q33 = np.nanpercentile(voe_ann, 33)
    voe_q67 = np.nanpercentile(voe_ann, 67)
    pc2_q33 = np.percentile(pc2, 33)
    pc2_q67 = np.percentile(pc2, 67)

    # (e) VOE tercile → SE China short/long
    ax = fig.add_subplot(gs[2, 0])
    lo_mask_e = voe_ann <= voe_q33; hi_mask_e = voe_ann >= voe_q67
    x_pos = 0
    for ht_name, ht_arr in [("Short", hfd_short), ("Long", hfd_long)]:
        rn = "SE China"; col = RC[rn]
        lo_vals = ht_arr[rn][lo_mask_e]; hi_vals = ht_arr[rn][hi_mask_e]
        al_lo, al_hi = 0.3, 0.8
        bp_lo = ax.boxplot([lo_vals], positions=[x_pos], widths=0.55,
                            patch_artist=True, showfliers=False,
                            medianprops=dict(color="k", lw=1.1),
                            whiskerprops=dict(color="#333", lw=0.75),
                            capprops=dict(color="#333", lw=0.75))
        bp_lo["boxes"][0].set(facecolor=col, alpha=al_lo, edgecolor=col, lw=0.9)
        bp_hi = ax.boxplot([hi_vals], positions=[x_pos + 0.7], widths=0.55,
                            patch_artist=True, showfliers=False,
                            medianprops=dict(color="k", lw=1.1),
                            whiskerprops=dict(color="#333", lw=0.75),
                            capprops=dict(color="#333", lw=0.75))
        bp_hi["boxes"][0].set(facecolor=col, alpha=al_hi, edgecolor=col, lw=0.9)
        _, pv = mannwhitneyu(lo_vals, hi_vals, alternative="two-sided")
        ym = max(np.max(lo_vals), np.max(hi_vals)) * 1.05
        ax.text(x_pos + 0.35, ym, sig_label(pv), ha="center", va="bottom",
                fontsize=13, fontweight="bold")
        x_pos += 2.0
    ax.set_xticks([0.35, 2.35])
    ax.set_xticklabels(["Short\n(SE Ch.)", "Long\n(SE Ch.)"], fontsize=12)
    ax.set_ylabel("HFD freq (events/grid)")
    ax.set_title("(e) VOE tercile \u2192 SE China HFD", loc="left", fontweight="bold", pad=5)
    hs = [plt.Rectangle((0, 0), 1, 1, fc="#888", alpha=0.3, ec="k", lw=0.5),
          plt.Rectangle((0, 0), 1, 1, fc="#888", alpha=0.8, ec="k", lw=0.5)]
    ax.legend(hs, ["Low VOE", "High VOE"], frameon=False, fontsize=12, loc="upper left")
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65); despine(ax)

    # (f) VON tercile → Korea/Japan total frequency
    m_von_valid = np.isfinite(von_ann)
    von_q33_v = np.nanpercentile(von_ann[m_von_valid], 33)
    von_q67_v = np.nanpercentile(von_ann[m_von_valid], 67)
    lo_mask_n = (von_ann <= von_q33_v) & m_von_valid
    hi_mask_n = (von_ann >= von_q67_v) & m_von_valid
    ax = fig.add_subplot(gs[2, 1:])
    x_pos = 0
    for rn in ["Korea", "Japan"]:
        col = RC[rn]
        lo_vals = hfd_total[rn][lo_mask_n]; hi_vals = hfd_total[rn][hi_mask_n]
        al_lo, al_hi = 0.3, 0.8
        bp_lo = ax.boxplot([lo_vals], positions=[x_pos], widths=0.55,
                            patch_artist=True, showfliers=False,
                            medianprops=dict(color="k", lw=1.1),
                            whiskerprops=dict(color="#333", lw=0.75),
                            capprops=dict(color="#333", lw=0.75))
        bp_lo["boxes"][0].set(facecolor=col, alpha=al_lo, edgecolor=col, lw=0.9)
        bp_hi = ax.boxplot([hi_vals], positions=[x_pos + 0.7], widths=0.55,
                            patch_artist=True, showfliers=False,
                            medianprops=dict(color="k", lw=1.1),
                            whiskerprops=dict(color="#333", lw=0.75),
                            capprops=dict(color="#333", lw=0.75))
        bp_hi["boxes"][0].set(facecolor=col, alpha=al_hi, edgecolor=col, lw=0.9)
        _, pv = mannwhitneyu(lo_vals, hi_vals, alternative="two-sided")
        ym = max(np.max(lo_vals), np.max(hi_vals)) * 1.05
        ax.text(x_pos + 0.35, ym, sig_label(pv), ha="center", va="bottom",
                fontsize=13, fontweight="bold")
        x_pos += 2.0
    ax.set_xticks([0.35, 2.35])
    ax.set_xticklabels(["Korea", "Japan"], fontsize=12)
    ax.set_ylabel("HFD total freq (events/grid)")
    ax.set_title("(f) VON tercile \u2192 Korea/Japan HFD frequency", loc="left",
                 fontweight="bold", pad=5)
    hs2 = [plt.Rectangle((0, 0), 1, 1, fc="#888", alpha=0.3, ec="k", lw=0.5),
           plt.Rectangle((0, 0), 1, 1, fc="#888", alpha=0.8, ec="k", lw=0.5)]
    ax.legend(hs2, ["Low VON", "High VON"], frameon=False, fontsize=12, loc="upper left")
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65); despine(ax)

    for ext in ["png", "pdf"]:
        p = f"{OUTD}/Fig3_VOE_VON_HFD.{ext}"
        fig.savefig(p, dpi=300)
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
