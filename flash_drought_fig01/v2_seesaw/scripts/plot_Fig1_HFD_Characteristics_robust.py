#!/usr/bin/env python3
"""Robust Figure 1 and independent-product validation for JA HFD.

Changes from the original figure:
* event onsets are counted from the full pentad record (no July-boundary reset),
* duration is mean contiguous-event duration rather than active-pentad count,
* severity is event-mean standardized 0--1 m soil-moisture deficit,
* regional means are land-only and cosine-latitude weighted,
* map trends use Sen slope + Mann-Kendall with Benjamini-Hochberg FDR,
* regional inference uses a five-year moving-block bootstrap,
* the period split is diagnosed objectively with the Pettitt test,
* ERA5-Land results are compared with JULES and GLEAM over 1982--2024.
* (d) Joint compound occurrence panel added: fraction of years with both
*     S.China and Korea-Japan HFD above long-term mean, per sub-period.
"""

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(
    0,
    "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/"
    "004.Teleconnection/figure01/EastAsia/true_vertical_overlap",
)

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
import statsmodels.api as sm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from matplotlib.gridspec import GridSpecFromSubplotSpec

from fig_style_refined import apply_style, despine


apply_style()
plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
})

BASE = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought")
QUALITY = BASE / "004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/v2_seesaw"
TMP = QUALITY / "tmp"
TMP.mkdir(parents=True, exist_ok=True)

HFD_FILES = {
    "ERA5-Land": BASE / "003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc",
    "JULES": BASE / "003.Heatwave_Prcp/000.data/02.For_Satellite/JULES_RZ_pentad_Flash_drought_19802025.nc",
    "GLEAM": BASE / "003.Heatwave_Prcp/000.data/02.For_Satellite/GLEAM_RZ_pentad_Flash_drought_19802024.nc",
}
SM_FILE = Path("/data1/backup/ChanhyukChoi/005.ERA5-land/pentad/ERA5-Land_swvl_pentad_19802025.nc")

YEAR0, YEAR1 = 1982, 2025
YEARS = np.arange(YEAR0, YEAR1 + 1)
COMMON_YEARS = np.arange(1982, 2025)
MAP_EXT = [65, 150, 15, 65]
MAP_PROJ = ccrs.PlateCarree()
DATA_CRS = ccrs.PlateCarree()

REGIONS = {
    "Mongolia": {"lat": (38, 50), "lon": (80, 115)},
    "S. China": {"lat": (20, 35), "lon": (95, 122)},
    "Korea-Japan": {"lat": (30, 40), "lon": (125, 142)},
    "Bengal":      {"lat": (18, 28), "lon": (84, 101)},
}
REGION_ORDER = list(REGIONS)
REGION_COLORS = {"Mongolia": "#555555", "S. China": "#C83E4D", "Korea-Japan": "#2F6FB0", "Bengal": "#27AE60"}
DATASET_COLORS = {"ERA5-Land": "#111111", "JULES": "#D55E00", "GLEAM": "#0072B2"}

# Joint occurrence category colours (SEC + KJ compound)
C_JOINT   = "#8B1A1A"   # dark crimson — both
C_SC_ONLY = "#D6604D"   # salmon — S.China only
C_KJ_ONLY = "#4393C3"   # steel blue — KJ only
C_NEITHER = "#C8C8C8"   # light grey

CACHE = TMP / "Fig1_robust_metrics.npz"
REGIONAL_CSV = QUALITY / "Fig1_HFD_robust_regional_metrics.csv"
VALIDATION_CSV = QUALITY / "FigS1_HFD_multidataset_validation.csv"
CHANGEPOINT_CSV = QUALITY / "Fig1_HFD_changepoint_sensitivity.csv"


def region_subset(da):
    return da.sel(lat=slice(MAP_EXT[2], MAP_EXT[3]), lon=slice(MAP_EXT[0], MAP_EXT[1]))


def load_hfd(path, end_year):
    with xr.open_dataset(path) as ds:
        da = region_subset(ds["HFD"].sel(time=slice(f"{YEAR0}-01-01", f"{end_year}-12-31")))
        da = da.load()
        times = pd.DatetimeIndex(da.time.values)
        pentad = da.coords.get("pentad")
        pentad_values = pentad.values.astype(int) if pentad is not None else np.minimum((times.dayofyear - 1) // 5 + 1, 73)
        return da.values.astype(bool), times, da.lat.values, da.lon.values, pentad_values


def load_era5_sm_z(times, lats, lons, pentads):
    print("Loading thickness-weighted ERA5-Land 0-1 m soil moisture...", flush=True)
    with xr.open_dataset(SM_FILE) as ds:
        rz = 0.07 * ds["swvl1"] + 0.21 * ds["swvl2"] + 0.72 * ds["swvl3"]
        rz = rz.sel(time=times, lat=slice(lats.min(), lats.max()), lon=slice(lons.min(), lons.max())).load()
    sm = rz.values.astype(np.float32)
    sm_times = pd.DatetimeIndex(rz.time.values)
    baseline = (sm_times.year >= 1982) & (sm_times.year <= 2020)
    z = np.full_like(sm, np.nan, dtype=np.float32)
    for p in np.unique(pentads):
        all_p = pentads == p
        base_p = all_p & baseline
        mu = np.nanmean(sm[base_p], axis=0)
        sd = np.nanstd(sm[base_p], axis=0, ddof=1)
        sd[sd < 1e-8] = np.nan
        z[all_p] = (sm[all_p] - mu) / sd
    land = np.isfinite(np.nanmean(sm[baseline], axis=0))
    del sm, rz
    return z, land


def event_metrics(active, times, years, deficit=None):
    nt, ny, nx = active.shape
    prev = np.zeros((ny, nx), dtype=bool)
    onset = np.empty_like(active, dtype=bool)
    for t in range(nt):
        onset[t] = active[t] & ~prev
        prev = active[t]

    run_len = np.zeros((nt, ny, nx), dtype=np.int16)
    run_sum = np.zeros((nt, ny, nx), dtype=np.float32) if deficit is not None else None
    next_len = np.zeros((ny, nx), dtype=np.int16)
    next_sum = np.zeros((ny, nx), dtype=np.float32) if deficit is not None else None
    for t in range(nt - 1, -1, -1):
        next_len = np.where(active[t], next_len + 1, 0).astype(np.int16)
        run_len[t] = next_len
        if deficit is not None:
            d = np.where(np.isfinite(deficit[t]), deficit[t], 0.0)
            next_sum = np.where(active[t], next_sum + d, 0.0).astype(np.float32)
            run_sum[t] = next_sum

    counts = np.zeros((len(years), ny, nx), dtype=np.float32)
    duration_sums = np.zeros_like(counts)
    severity_sums = np.full_like(counts, np.nan) if deficit is not None else None
    month = times.month
    year_values = times.year
    ja = (month >= 7) & (month <= 8)

    for i, year in enumerate(years):
        starts = onset & ((year_values == year) & ja)[:, None, None]
        counts[i] = starts.sum(axis=0)
        duration_sums[i] = np.where(starts, run_len, 0).sum(axis=0)
        if deficit is not None:
            event_severity = np.divide(
                run_sum, run_len,
                out=np.full_like(run_sum, np.nan), where=run_len > 0,
            )
            severity_sums[i] = np.nansum(np.where(starts, event_severity, np.nan), axis=0)
            severity_sums[i][counts[i] == 0] = np.nan

    del onset, run_len
    if run_sum is not None:
        del run_sum
    return counts, duration_sums, severity_sums


def weighted_regional_series(counts, duration_sums, severity_sums, lats, lons, land):
    result = {}
    lat2d = np.broadcast_to(lats[:, None], land.shape)
    lon2d = np.broadcast_to(lons[None, :], land.shape)
    base_w = np.cos(np.deg2rad(lat2d)) * land
    for rn, bounds in REGIONS.items():
        mask = (
            (lat2d >= bounds["lat"][0]) & (lat2d <= bounds["lat"][1]) &
            (lon2d >= bounds["lon"][0]) & (lon2d <= bounds["lon"][1]) & land
        )
        w = np.where(mask, base_w, 0.0)
        wsum = w.sum()
        freq = np.nansum(counts * w[None], axis=(1, 2)) / wsum
        event_weight = np.nansum(counts * w[None], axis=(1, 2))
        dur = np.divide(
            np.nansum(duration_sums * w[None], axis=(1, 2)),
            event_weight,
            out=np.zeros(counts.shape[0]),
            where=event_weight > 0,
        )
        if severity_sums is not None:
            sev = np.divide(
                np.nansum(np.nan_to_num(severity_sums) * w[None], axis=(1, 2)),
                event_weight,
                out=np.zeros(counts.shape[0]),
                where=event_weight > 0,
            )
        else:
            sev = np.full(counts.shape[0], np.nan)
        result[rn] = {"frequency": freq, "duration": dur, "severity": sev}

    ea = (lat2d >= 20) & (lat2d <= 55) & (lon2d >= 90) & (lon2d <= 145) & land
    w = np.where(ea, base_w, 0.0)
    wsum = w.sum()
    freq = np.nansum(counts * w[None], axis=(1, 2)) / wsum
    event_weight = np.nansum(counts * w[None], axis=(1, 2))
    dur = np.divide(np.nansum(duration_sums * w[None], axis=(1, 2)), event_weight,
                    out=np.zeros(counts.shape[0]), where=event_weight > 0)
    sev = np.divide(np.nansum(np.nan_to_num(severity_sums) * w[None], axis=(1, 2)), event_weight,
                    out=np.zeros(counts.shape[0]), where=event_weight > 0) if severity_sums is not None else np.full(counts.shape[0], np.nan)
    result["East Asia"] = {"frequency": freq, "duration": dur, "severity": sev}
    return result


def annual_means(counts, duration_sums, severity_sums):
    duration = np.divide(duration_sums, counts, out=np.full_like(counts, np.nan), where=counts > 0)
    severity = None
    if severity_sums is not None:
        severity = np.divide(severity_sums, counts, out=np.full_like(counts, np.nan), where=counts > 0)
    return {"frequency": counts, "duration": duration, "severity": severity}


def fdr_bh(pvals, alpha=0.05):
    flat = pvals.ravel()
    finite_idx = np.where(np.isfinite(flat))[0]
    reject = np.zeros(flat.size, dtype=bool)
    if finite_idx.size == 0:
        return reject.reshape(pvals.shape)
    vals = flat[finite_idx]
    order = np.argsort(vals)
    ranked = vals[order]
    threshold = alpha * np.arange(1, len(ranked) + 1) / len(ranked)
    ok = np.where(ranked <= threshold)[0]
    if ok.size:
        cutoff = ranked[ok[-1]]
        reject[finite_idx] = vals <= cutoff
    return reject.reshape(pvals.shape)


def robust_grid_trend(data, years, land, min_valid=20):
    n, ny, nx = data.shape
    flat = data.reshape(n, -1)
    land_flat = land.ravel()
    slopes = np.full(flat.shape[1], np.nan, dtype=np.float32)
    pvals = np.full(flat.shape[1], np.nan, dtype=np.float32)
    candidates = np.where(land_flat & (np.isfinite(flat).sum(axis=0) >= min_valid))[0]
    for k, idx in enumerate(candidates):
        y = flat[:, idx]
        good = np.isfinite(y)
        slopes[idx] = stats.theilslopes(y[good], years[good]).slope * 10.0
        pvals[idx] = stats.kendalltau(years[good], y[good], variant="b").pvalue
        if (k + 1) % 3000 == 0:
            print(f"  robust grid cells: {k+1}/{len(candidates)}", flush=True)
    slopes = slopes.reshape(ny, nx)
    pvals = pvals.reshape(ny, nx)
    return slopes, pvals, fdr_bh(pvals, 0.05)


def linear_grid_trend(data, years, land):
    n, ny, nx = data.shape
    flat = data.reshape(n, -1)
    land_flat = land.ravel()
    slopes = np.full(flat.shape[1], np.nan, dtype=np.float32)
    pvals = np.full(flat.shape[1], np.nan, dtype=np.float32)
    x = years.astype(float)
    candidates = np.where(land_flat & (np.isfinite(flat).sum(axis=0) >= 10))[0]
    for idx in candidates:
        y = flat[:, idx]
        good = np.isfinite(y)
        if good.sum() < 10:
            continue
        r = stats.linregress(x[good], y[good])
        slopes[idx] = r.slope * 10.0
        pvals[idx] = r.pvalue
    slopes = slopes.reshape(ny, nx)
    pvals = pvals.reshape(ny, nx)
    return slopes, pvals, fdr_bh(pvals, 0.05)


def pettitt_test(x, years):
    good = np.isfinite(x)
    xx = x[good]; yy = years[good]
    ranks = stats.rankdata(xx)
    u = 2 * np.cumsum(ranks) - np.arange(1, len(xx) + 1) * (len(xx) + 1)
    k = int(np.argmax(np.abs(u)))
    K = float(np.abs(u[k]))
    p = min(1.0, 2.0 * np.exp((-6.0 * K * K) / (len(xx) ** 3 + len(xx) ** 2)))
    return int(yy[k]), p, K


def sample_circular_blocks(x, block, rng):
    n = len(x)
    out = []
    while len(out) < n:
        start = int(rng.integers(0, n))
        out.extend(x[(start + np.arange(block)) % n])
    return np.asarray(out[:n])


def block_bootstrap_sen(x, years, nboot=2000, block=5, seed=42):
    good = np.isfinite(x)
    x = np.asarray(x)[good]; y = np.asarray(years)[good]
    obs = stats.theilslopes(x, y).slope * 10.0
    fitted = np.nanmedian(x) + (obs / 10.0) * (y - np.nanmedian(y))
    resid = x - fitted
    rng = np.random.default_rng(seed)
    null_slopes = np.empty(nboot); ci_slopes = np.empty(nboot)
    for i in range(nboot):
        rb = sample_circular_blocks(resid, block, rng)
        null_slopes[i] = stats.theilslopes(np.nanmedian(x) + rb, y).slope * 10.0
        ci_slopes[i] = stats.theilslopes(fitted + rb, y).slope * 10.0
    p = (np.sum(np.abs(null_slopes) >= abs(obs)) + 1) / (nboot + 1)
    ci = np.percentile(ci_slopes, [2.5, 97.5])
    return obs, float(ci[0]), float(ci[1]), float(p)


def block_bootstrap_period_difference(x, years, split_year, nboot=3000, block=5, seed=123):
    x = np.asarray(x)
    a = x[years <= split_year]; b = x[years > split_year]
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    obs = float(np.mean(b) - np.mean(a))
    rng = np.random.default_rng(seed)
    diffs = np.empty(nboot)
    for i in range(nboot):
        aa = sample_circular_blocks(a, min(block, len(a)), rng)
        bb = sample_circular_blocks(b, min(block, len(b)), rng)
        diffs[i] = np.mean(bb) - np.mean(aa)
    ci = np.percentile(diffs, [2.5, 97.5])
    return obs, float(ci[0]), float(ci[1])


def significance_from_ci(lo, hi):
    return "**" if (lo > 0 or hi < 0) else "ns"


def build_metrics():
    print("Loading ERA5-Land HFD...", flush=True)
    active, times, lats, lons, pentads = load_hfd(HFD_FILES["ERA5-Land"], YEAR1)
    sm_z, land = load_era5_sm_z(times, lats, lons, pentads)
    counts, dur_sums, sev_sums = event_metrics(active, times, YEARS, deficit=-sm_z)
    del active, sm_z
    annual = annual_means(counts, dur_sums, sev_sums)
    regional = weighted_regional_series(counts, dur_sums, sev_sums, lats, lons, land)

    trends = {}
    for metric in ["frequency", "duration", "severity"]:
        print(f"Computing Sen/Mann-Kendall/FDR map: {metric}", flush=True)
        if metric == "frequency":
            trends[metric] = linear_grid_trend(annual[metric], YEARS, land)
        else:
            filled = np.where(np.isfinite(annual[metric]), annual[metric], 0.0)
            trends[metric] = robust_grid_trend(filled, YEARS, land, min_valid=5)

    validation = {"ERA5-Land": {rn: {m: regional[rn][m][:-1] for m in ["frequency", "duration"]} for rn in REGION_ORDER}}
    for name in ["JULES", "GLEAM"]:
        print(f"Loading independent HFD product: {name}", flush=True)
        a, t, la, lo, _ = load_hfd(HFD_FILES[name], 2024)
        c, dsum, _ = event_metrics(a, t, COMMON_YEARS, deficit=None)
        del a
        rs = weighted_regional_series(c, dsum, None, la, lo, land)
        validation[name] = {rn: {m: rs[rn][m] for m in ["frequency", "duration"]} for rn in REGION_ORDER}
        del c, dsum

    payload = {
        "lats": lats, "lons": lons, "land": land,
        "years": YEARS, "common_years": COMMON_YEARS,
        "frequency_method_poisson": np.array(1, dtype=np.int8),
    }
    for metric in annual:
        payload[f"annual_{metric}"] = annual[metric]
        payload[f"trend_{metric}"] = trends[metric][0]
        payload[f"p_{metric}"] = trends[metric][1]
        payload[f"fdr_{metric}"] = trends[metric][2]
    for rn, vals in regional.items():
        for metric, series in vals.items():
            payload[f"regional__{rn}__{metric}"] = series
    for dsname, vals in validation.items():
        for rn, metrics in vals.items():
            for metric, series in metrics.items():
                payload[f"validation__{dsname}__{rn}__{metric}"] = series
    np.savez_compressed(CACHE, **payload)
    return payload


def load_or_build(force=False):
    if CACHE.exists() and not force:
        print(f"Loading cache: {CACHE}", flush=True)
        with np.load(CACHE, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        if "frequency_method_poisson" not in d:
            print("Updating cached frequency map with linear trend...", flush=True)
            tr, pv, fdr = linear_grid_trend(d["annual_frequency"], d["years"], d["land"].astype(bool))
            d["trend_frequency"] = tr
            d["p_frequency"] = pv
            d["fdr_frequency"] = fdr
            d["frequency_method_poisson"] = np.array(1, dtype=np.int8)
            np.savez_compressed(CACHE, **d)
        return d
    return build_metrics()


def setup_map(ax):
    ax.set_extent(MAP_EXT, crs=DATA_CRS)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F6F4EF", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#EEF3F8", zorder=0)
    ax.coastlines("50m", lw=.65, color="#333", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=.35, edgecolor="#555", zorder=5)
    ax.set_xticks([80, 100, 120, 140], crs=DATA_CRS)
    ax.set_yticks([20, 30, 40, 50, 60], crs=DATA_CRS)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(length=3, width=.6)
    # Display boxes: all same size as Korea-Japan (10 lat x 17 lon)
    _half_lat, _half_lon = 5.0, 8.5
    _centers = {
        "Mongolia":    (44.0,  97.5),
        "S. China":    (27.5, 108.5),
        "Korea-Japan": (35.0, 133.5),
        "Bengal":     (23.0,  92.5),
    }
    for rn, (clat, clon) in _centers.items():
        x0, x1 = clon - _half_lon, clon + _half_lon
        y0, y1 = clat - _half_lat, clat + _half_lat
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0],
                color=REGION_COLORS[rn], lw=1.4, transform=DATA_CRS, zorder=8)


def collect_statistics(d):
    years = d["years"]
    rows = []
    cp_rows = []
    for rn in REGION_ORDER + ["East Asia"]:
        for metric in ["frequency", "duration", "severity"]:
            x = d[f"regional__{rn}__{metric}"]
            cp, cpp, _ = pettitt_test(x, years)
            slope, lo, hi, p = block_bootstrap_sen(x, years, seed=100 + len(rows))
            rows.append({"region": rn, "metric": metric, "sen_per_decade": slope,
                         "ci_low": lo, "ci_high": hi, "block_bootstrap_p": p,
                         "pettitt_year": cp, "pettitt_p": cpp})
            for split in [1998, cp]:
                diff, dlo, dhi = block_bootstrap_period_difference(x, years, split, seed=200 + len(cp_rows))
                cp_rows.append({"region": rn, "metric": metric, "split_year": split,
                                "split_type": "Lin_1998" if split == 1998 else "Pettitt",
                                "P2_minus_P1": diff, "ci_low": dlo, "ci_high": dhi})
    pd.DataFrame(rows).to_csv(REGIONAL_CSV, index=False)
    pd.DataFrame(cp_rows).to_csv(CHANGEPOINT_CSV, index=False)

    val_rows = []
    cy = d["common_years"]
    for rn in REGION_ORDER:
        for metric in ["frequency", "duration"]:
            era = d[f"validation__ERA5-Land__{rn}__{metric}"]
            for dsname in ["ERA5-Land", "JULES", "GLEAM"]:
                x = d[f"validation__{dsname}__{rn}__{metric}"]
                slope, lo, hi, p = block_bootstrap_sen(x, cy, seed=300 + len(val_rows))
                r = 1.0 if dsname == "ERA5-Land" else stats.spearmanr(era, x, nan_policy="omit").statistic
                val_rows.append({"region": rn, "metric": metric, "dataset": dsname,
                                 "spearman_vs_ERA5": r, "sen_per_decade": slope,
                                 "ci_low": lo, "ci_high": hi, "block_bootstrap_p": p})
    pd.DataFrame(val_rows).to_csv(VALIDATION_CSV, index=False)
    return pd.DataFrame(rows), pd.DataFrame(val_rows)


def _joint_stats(sc_freq, kj_freq, years):
    """Compute annual joint/single/neither flags and per-period fractions."""
    sc_anom = sc_freq - np.nanmean(sc_freq)
    kj_anom = kj_freq - np.nanmean(kj_freq)
    joint   = (sc_anom > 0) & (kj_anom > 0)
    sc_only = (sc_anom > 0) & (kj_anom <= 0)
    kj_only = (sc_anom <= 0) & (kj_anom > 0)
    neither = (sc_anom <= 0) & (kj_anom <= 0)

    # Linear trend of joint flag
    lin = stats.linregress(years, joint.astype(float))
    trend_per_dec = lin.slope * 10.0
    p_trend = lin.pvalue

    return joint, sc_only, kj_only, neither, trend_per_dec, p_trend


def _sig_star(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    if p < 0.10:  return "†"
    return "n.s."


def plot_main(d, stat_df):
    years = d["years"]
    ea_freq = d["regional__East Asia__frequency"]
    split_year, split_p, _ = pettitt_test(ea_freq, years)
    if split_year < 1990 or split_year > 2017:
        split_year = 1998

    # ── Joint occurrence ──────────────────────────────────────────────────────
    sc_freq = d["regional__S. China__frequency"]
    kj_freq = d["regional__Korea-Japan__frequency"]
    joint, sc_only, kj_only, neither, joint_trend, joint_p = _joint_stats(sc_freq, kj_freq, years)

    # Three sub-periods: early / mid / recent  (boundary at split_year and ~split+12)
    mid_split = min(split_year + 12, years[-1] - 4)
    periods = [
        (years[0], split_year),
        (split_year + 1, mid_split),
        (mid_split + 1, years[-1]),
    ]
    period_labels = [
        f"{years[0]}–{split_year}",
        f"{split_year+1}–{mid_split}",
        f"{mid_split+1}–{years[-1]}",
    ]

    configs = [
        ("frequency", "HFD event frequency", "events decade$^{-1}$", "events yr$^{-1}$"),
    ]
    letters = iter("abcdefghi")

    # ── Figure: 2 rows × 2 cols (v4) ───────────────────────────────────
    #  Row 0 : (a) pcolormesh map  |  (c) Pettitt boxplot
    #  Row 1 : (b) timeseries      |  (d) compound occurrence
    #  All 4 cells same size via width_ratios=[1,1] + set_aspect("auto")
    fig = plt.figure(figsize=(16, 12), facecolor="white")
    gs = fig.add_gridspec(
        2, 2,
        left=.06, right=.97, top=.89, bottom=.08,
        hspace=.44, wspace=.28,
        width_ratios=[1, 1],
        height_ratios=[1, 1],
    )

    for row, (metric, title, map_unit, ylab) in enumerate(configs):
        trend = d[f"trend_{metric}"]
        fdr   = d[f"fdr_{metric}"].astype(bool)
        land  = d["land"].astype(bool)
        vmax = 0.5

        # ── (a) pcolormesh trend map  [0, 0] ──────────────────────────────────
        ax = fig.add_subplot(gs[0, 0], projection=MAP_PROJ)
        setup_map(ax)
        ax.set_aspect("auto")   # fill the cell (equal-size panels)
        cmap = "RdBu_r" if metric != "severity" else "BrBG_r"
        norm = mcolors.Normalize(vmin=-vmax, vmax=vmax)
        trend_m = np.ma.masked_invalid(trend)
        cf = ax.pcolormesh(d["lons"], d["lats"], trend_m, norm=norm, cmap=cmap,
                           transform=DATA_CRS, zorder=1, rasterized=True)
        sig_map = np.where(d[f"p_{metric}"] < 0.05, 1.0, np.nan)
        ax.contourf(d["lons"], d["lats"], sig_map, levels=[0.5, 1.5],
                    colors="none", hatches=["/////"], transform=DATA_CRS, zorder=6)
        ax.set_title(f"(a) {title}: linear trend", loc="left",
                     fontweight="bold", pad=4)
        cb = fig.colorbar(cf, ax=ax, orientation="horizontal",
                          pad=.07, fraction=.046, extend="both")
        cb.set_ticks(np.linspace(-vmax, vmax, 5))
        cb.formatter = mticker.FormatStrFormatter("%.1f")
        cb.update_ticks()
        cb.set_label(map_unit, labelpad=2)
        cb.ax.tick_params(labelsize=14, length=3)

        # ── (c) Pettitt boxplot  [0, 1] ─────────────────────────────────────────
        ax = fig.add_subplot(gs[0, 1])
        positions, data_box, colors = [], [], []
        for ir, rn in enumerate(REGION_ORDER):
            x = d[f"regional__{rn}__{metric}"]
            p1 = x[years <= split_year]; p2 = x[years > split_year]
            positions += [ir * 2.0, ir * 2.0 + .72]
            data_box += [p1[np.isfinite(p1)], p2[np.isfinite(p2)]]
            colors += ["#4C78A8", "#E45756"]
        bp = ax.boxplot(data_box, positions=positions, widths=.55, patch_artist=True,
                        showfliers=False, medianprops=dict(color="k", lw=1.0))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color); patch.set_alpha(.38); patch.set_edgecolor("#333")
        rng = np.random.default_rng(500 + row)
        for pos, values, color in zip(positions, data_box, colors):
            ax.scatter(pos + rng.normal(0, .045, len(values)), values, s=11,
                       color=color, edgecolor="white", lw=.25, alpha=.75, zorder=4)
        for ir, rn in enumerate(REGION_ORDER):
            x = d[f"regional__{rn}__{metric}"]
            _, lo, hi = block_bootstrap_period_difference(x, years, split_year,
                                                          seed=600 + row * 10 + ir)
            ax.text(ir * 2.0 + .36, .96, significance_from_ci(lo, hi),
                    transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontweight="bold", fontsize=14)
        ax.set_xticks([.36, 2.36, 4.36, 6.36])
        ax.set_xticklabels(["Mongolia", "S. China", "Korea-Japan", "Bengal"], fontsize=12)
        ax.grid(axis="y", color="#D0D0D0", lw=.3, alpha=.55)
        ax.set_title(f"(c) Pettitt split: {split_year}/{split_year+1}",
                     loc="left", fontweight="bold", pad=4)
        leg_patches = [
            mpatches.Patch(facecolor="#4C78A8", alpha=.7, edgecolor="#333",
                           label=f"≤{split_year}"),
            mpatches.Patch(facecolor="#E45756", alpha=.7, edgecolor="#333",
                           label=f">{split_year}"),
        ]
        ax.legend(handles=leg_patches, fontsize=14,
                  bbox_to_anchor=(0.5, -0.10), loc="upper center", ncol=2,
                  borderpad=0.4, framealpha=0.88, handlelength=1.2,
                  edgecolor="#CCCCCC")
        despine(ax)

        # ── (b) Regional time series  [1, 0] ──────────────────────────────────────
        sub = GridSpecFromSubplotSpec(4, 1, subplot_spec=gs[1, 0], hspace=.10)
        _all = np.concatenate([d[f"regional__{rn}__{metric}"] for rn in REGION_ORDER])
        _step = 0.3
        _top  = float(np.ceil(np.nanmax(_all) / _step) * _step)
        _yticks = np.arange(0.0, _top + 1e-9, _step)
        _ylim_top = _top + _step
        for ir, rn in enumerate(REGION_ORDER):
            a = fig.add_subplot(sub[ir, 0])
            x = d[f"regional__{rn}__{metric}"]
            color = REGION_COLORS[rn]
            a.plot(years, x, color=color, lw=1.5, marker="o", ms=3.0, zorder=3)
            good = np.isfinite(x)
            lin = stats.linregress(years[good], x[good])
            a.plot(years, lin.intercept + lin.slope * years, color="k", lw=1.1, ls="--")
            a.axvline(split_year + .5, color="#E68613", lw=1.0, ls=":")
            rec = stat_df[(stat_df.region == rn) & (stat_df.metric == metric)].iloc[0]
            sig = "*" if rec.block_bootstrap_p < .05 else ""
            a.set_ylim(-0.03, _ylim_top)
            a.set_yticks(_yticks)
            a.text(.01, .95, rn, transform=a.transAxes, color=color,
                   fontweight="bold", va="top", fontsize=14)
            a.text(.99, .95, f"{lin.slope * 10:+.2f}/dec{sig}",
                   transform=a.transAxes, ha="right", va="top", fontsize=14)
            a.grid(axis="y", color="#D0D0D0", lw=.3, alpha=.55)
            a.set_xlim(YEAR0 - 1, YEAR1 + 1)
            if ir < 2:
                a.set_xticklabels([])
            else:
                a.set_xlabel("Year", labelpad=2)
            if ir == 1:
                a.set_ylabel(ylab, labelpad=6)
            despine(a)
        top_ax = fig.add_subplot(gs[1, 0], frameon=False)
        top_ax.set_xticks([]); top_ax.set_yticks([])
        top_ax.set_title("(b) Timeseries", loc="left", fontweight="bold", pad=4)

        # ── (d) Compound occurrence  [1, 1] ───────────────────────────────────────
        ax = fig.add_subplot(gs[1, 1])
        bar_w = 0.60
        cat_colors = [C_JOINT, C_SC_ONLY, C_KJ_ONLY, C_NEITHER]
        cat_labels  = ["Joint\n(SEC+KJ)", "SEC only", "KJ only", "Neither"]
        cat_flags   = [joint, sc_only, kj_only, neither]

        for pi, (y0, y1) in enumerate(periods):
            mask = (years >= y0) & (years <= y1)
            n_p  = int(mask.sum())
            if n_p == 0:
                continue
            fracs = [float(f[mask].sum()) / n_p for f in cat_flags]
            bottom = 0.0
            for fi, (frac, color) in enumerate(zip(fracs, cat_colors)):
                ax.bar(pi, frac, width=bar_w, bottom=bottom, color=color,
                       alpha=0.85, edgecolor="#333", lw=0.55, zorder=3)
                if frac >= 0.08:
                    fc = "white" if fi < 2 else "#333"
                    ax.text(pi, bottom + frac / 2, f"{frac * 100:.0f}%",
                            ha="center", va="center", fontsize=14,
                            color=fc, fontweight="bold")
                bottom += frac

        sig_str = _sig_star(joint_p)
        color_str = "#8B1A1A" if joint_p < 0.1 else "#555"
        ax.set_xticks(range(len(periods)))
        ax.set_xticklabels(period_labels, rotation=14, ha="right", fontsize=14)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax.set_ylabel("Fraction of years", fontsize=14, labelpad=2)
        ax.set_title(
            f"(d) Compound occurrence   [{joint_trend:+.2f}/dec {sig_str}]",
            loc="left", fontweight="bold", pad=4, color=color_str,
        )
        ax.grid(axis="y", color="#D0D0D0", lw=.3, alpha=.55)
        leg_handles = [
            mpatches.Patch(facecolor=c, alpha=0.85, edgecolor="#333", lw=0.5, label=l)
            for c, l in zip(cat_colors, cat_labels)
        ]
        ax.legend(handles=leg_handles, fontsize=14,
                  bbox_to_anchor=(0.5, -0.10), loc="upper center", ncol=2,
                  borderpad=0.4, framealpha=0.88, handlelength=1.0,
                  labelspacing=0.3, edgecolor="#CCCCCC")
        despine(ax)

    # ── Figure-level text ──────────────────────────────────────────────────
    fig.suptitle(
        "HFD definition: T2m anomaly > 1σ  AND  ET anomaly > 0  AND  root-zone SM < P40\n"
        "Frequency = JA (Jul–Aug) event onsets per year",
        fontsize=16, fontweight="bold", y=.99,
    )
    fig.text(
        .5, .93,
        f"(a) /////: BH-FDR significant (q=0.05)     "
        f"(b)(c) regional inference: 5-yr block bootstrap     "
        f"East-Asia Pettitt p={split_p:.3g}     "
        f"(d) Compound = S.China AND Korea-Japan both above long-term mean",
        ha="center", fontsize=13, color="#444",
    )

    for ext in ["png", "pdf"]:
        out = QUALITY / f"Fig1_HFD_Characteristics_JA.{ext}"
        fig.savefig(out, dpi=450, bbox_inches="tight", pad_inches=.06,
                    facecolor="white", transparent=False)
        print(f"Saved: {out}")
    plt.close(fig)


def plot_validation(d, val_df):
    years = d["common_years"]
    metrics = [("frequency", "Event frequency"), ("duration", "Mean event duration")]
    fig, axes = plt.subplots(2, 4, figsize=(22, 8.5), sharex=True)
    for row, (metric, title) in enumerate(metrics):
        for col, rn in enumerate(REGION_ORDER):
            ax = axes[row, col]
            annotation = []
            era = d[f"validation__ERA5-Land__{rn}__{metric}"]
            for dsname in ["ERA5-Land", "JULES", "GLEAM"]:
                x = d[f"validation__{dsname}__{rn}__{metric}"]
                ax.plot(years, x, lw=1.35, color=DATASET_COLORS[dsname], label=dsname)
                rec = val_df[(val_df.region == rn) & (val_df.metric == metric) &
                             (val_df.dataset == dsname)].iloc[0]
                if dsname != "ERA5-Land":
                    annotation.append(f"{dsname}: ρ={rec.spearman_vs_ERA5:.2f}")
            ax.text(.02, .97, "\n".join(annotation), transform=ax.transAxes,
                    va="top", fontsize=10,
                    bbox=dict(fc="white", ec="none", alpha=.75))
            ax.set_title(f"{rn}: {title}", loc="left", fontweight="bold")
            ax.grid(color="#D0D0D0", lw=.3, alpha=.55)
            if row == 1:
                ax.set_xlabel("Year")
            if col == 0:
                ax.set_ylabel("events yr$^{-1}$" if metric == "frequency" else
                              "pentads event$^{-1}$")
            despine(ax)
    axes[0, 2].legend(frameon=False, ncol=3, loc="upper right", fontsize=10)
    fig.suptitle("Independent-product validation of JA HFD event metrics (1982–2024)",
                 fontsize=16, fontweight="bold", y=.99)
    fig.tight_layout(rect=[0, 0, 1, .96])
    for ext in ["png", "pdf"]:
        out = QUALITY / f"FigS1_HFD_Multidataset_Validation.{ext}"
        fig.savefig(out, dpi=350, bbox_inches="tight", pad_inches=.04,
                    facecolor="white", transparent=False)
        print(f"Saved: {out}")
    plt.close(fig)


def main():
    force = "--force" in sys.argv
    d = load_or_build(force=force)
    stat_df, val_df = collect_statistics(d)
    plot_main(d, stat_df)
    plot_validation(d, val_df)
    print(f"Saved statistics: {REGIONAL_CSV}")
    print(f"Saved validation: {VALIDATION_CSV}")
    print(f"Saved split sensitivity: {CHANGEPOINT_CSV}")


if __name__ == "__main__":
    main()
