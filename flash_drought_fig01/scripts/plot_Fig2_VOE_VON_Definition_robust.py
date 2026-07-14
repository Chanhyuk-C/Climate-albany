#!/usr/bin/env python3
"""Robust Figure 2: 1-D zonal extent and true 2-D SAH-WNPSH overlap."""

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys
import glob
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpecFromSubplotSpec
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

from fig_style_refined import apply_style, despine


apply_style()
plt.rcParams.update({"font.size": 13, "axes.labelsize": 13, "axes.titlesize": 15,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})

G = 9.80665
Y0, Y1 = 1982, 2025
YEARS = np.arange(Y0, Y1 + 1)
BASE = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought")
DAILY = Path("/data1/ERA5/pressure_level/daily_1.0/000.priors")
DAILY_GPH = Path("/data1/ERA5/pressure_level/daily_1.0/geopotential")
QUALITY = BASE / "004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
CACHE_Z = QUALITY / "tmp/Fig2_robust_z_metrics.npz"
FIG1_CACHE = QUALITY / "tmp/Fig1_robust_metrics.npz"
SENS_CSV = QUALITY / "FigS2_ZE_overlap_threshold_sensitivity.csv"
ASSOC_CSV = QUALITY / "Fig2_ZE_overlap_robust_associations.csv"

PROJ = ccrs.PlateCarree()
EXT = [70, 165, 10, 55]
REGIONS = ["Mongolia", "S. China", "Korea-Japan"]
SAH_LEVELS = [12460, 12480, 12500, 12520]
WNP_LEVELS = [5860, 5880, 5900]
LAT_BANDS = [(20, 30), (25, 35), (30, 40)]
NOM_SAH, NOM_WNP = 12480, 5880


def roll_lon(da):
    return da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude").sel(longitude=slice(-40, 180))


def load_z_fields(force=False):
    if CACHE_Z.exists() and not force:
        with np.load(CACHE_Z) as z:
            return {k: z[k] for k in z.files}
    z200, z500 = [], []
    for year in YEARS:
        if year <= 2023:
            with xr.open_dataset(DAILY / f"ERA5davg_{year}.nc") as ds:
                sel = dict(latitude=slice(60, 5), time=slice(f"{year}-07-01", f"{year}-08-31"))
                a = roll_lon((ds["z"].sel(level=200, **sel) / G).mean("time").load())
                b = roll_lon((ds["z"].sel(level=500, **sel) / G).mean("time").load())
        else:
            files = sorted(glob.glob(str(DAILY_GPH / f"ERA5d_{year}07*.nc")) +
                           glob.glob(str(DAILY_GPH / f"ERA5d_{year}08*.nc")))
            with xr.open_mfdataset(files, combine="by_coords") as ds:
                zr = ds["z"].sel(latitude=slice(60, 5)).load()
                zr = zr.assign_coords(longitude=((zr.longitude + 180) % 360) - 180).sortby("longitude").sel(longitude=slice(-40, 180))
                a = zr.sel(level=200).mean("time") / G
                b = zr.sel(level=500).mean("time") / G
        if year == Y0:
            lats, lons = a.latitude.values, a.longitude.values
        z200.append(a.values.astype(np.float32)); z500.append(b.values.astype(np.float32))
        print(f"  loaded Z fields: {year}", flush=True)
    out = {"z200": np.asarray(z200), "z500": np.asarray(z500), "lats": lats, "lons": lons}
    np.savez_compressed(CACHE_Z, **out)
    return out


def compute_indices(z200, z500, lats, lons, sah_level, wnp_level, lat_band=(25, 35)):
    band = (lats >= lat_band[0]) & (lats <= lat_band[1])
    east = np.full(len(YEARS), np.nan)
    west = np.full(len(YEARS), np.nan)
    area = np.full(len(YEARS), np.nan)
    clon = np.full(len(YEARS), np.nan)
    clat = np.full(len(YEARS), np.nan)
    domain_lat = (lats >= 15) & (lats <= 45)
    domain_lon = (lons >= 70) & (lons <= 165)
    lat_sub = lats[domain_lat]
    lon_sub = lons[domain_lon]
    # Exact spherical cell areas for the regular 0.5-degree grid.
    dlat = np.deg2rad(np.median(np.abs(np.diff(lats))))
    dlon = np.deg2rad(np.median(np.abs(np.diff(lons))))
    earth_r = 6371.0
    cell_area = earth_r ** 2 * dlon * (np.sin(np.deg2rad(lat_sub) + dlat / 2) - np.sin(np.deg2rad(lat_sub) - dlat / 2))
    area2d = np.broadcast_to(cell_area[:, None], (len(lat_sub), len(lon_sub)))
    lon2d = np.broadcast_to(lon_sub[None], area2d.shape)
    lat2d = np.broadcast_to(lat_sub[:, None], area2d.shape)
    for i in range(len(YEARS)):
        sm = z200[i, band] >= sah_level
        east[i] = lons[sm.any(axis=0)].max() if sm.any() else np.nan
        lon_e = lons >= 100
        wm = z500[i, band][:, lon_e] >= wnp_level
        west[i] = lons[lon_e][wm.any(axis=0)].min() if wm.any() else np.nan
        ov = ((z200[i][np.ix_(domain_lat, domain_lon)] >= sah_level) &
              (z500[i][np.ix_(domain_lat, domain_lon)] >= wnp_level))
        weights = area2d * ov
        total = weights.sum()
        area[i] = total / 1e6
        if total > 0:
            clon[i] = (weights * lon2d).sum() / total
            clat[i] = (weights * lat2d).sum() / total
    return {"sah_east": east, "wnp_west": west, "ze": east - west,
            "overlap_area": area, "overlap_lon": clon, "overlap_lat": clat}


def detrend(v):
    v = np.asarray(v, float)
    good = np.isfinite(v)
    slope, intercept, *_ = stats.linregress(YEARS[good], v[good])
    out = np.full_like(v, np.nan)
    out[good] = v[good] - (slope * YEARS[good] + intercept)
    return out


def sample_blocks(n, block, rng):
    idx = []
    while len(idx) < n:
        start = int(rng.integers(0, n))
        idx.extend(((start + np.arange(block)) % n).tolist())
    return np.asarray(idx[:n])


def block_corr(x, y, nboot=4000, block=5, seed=1):
    good = np.isfinite(x) & np.isfinite(y)
    x = np.asarray(x)[good]; y = np.asarray(y)[good]
    obs = float(stats.pearsonr(x, y).statistic)
    rng = np.random.default_rng(seed)
    paired = np.empty(nboot); null = np.empty(nboot)
    n = len(x)
    for i in range(nboot):
        idx = sample_blocks(n, block, rng)
        paired[i] = stats.pearsonr(x[idx], y[idx]).statistic
        ix = sample_blocks(n, block, rng); iy = sample_blocks(n, block, rng)
        null[i] = stats.pearsonr(x[ix], y[iy]).statistic
    lo, hi = np.nanpercentile(paired, [2.5, 97.5])
    p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (nboot + 1)
    return obs, float(lo), float(hi), float(p)


def fdr_adjust(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p); ranked = p[order]; m = len(p)
    qrank = ranked * m / np.arange(1, m + 1)
    qrank = np.minimum.accumulate(qrank[::-1])[::-1]
    q = np.empty_like(qrank); q[order] = np.minimum(qrank, 1)
    return q


def load_hfd_frequency():
    with np.load(FIG1_CACHE) as z:
        return {rn: z[f"regional__{rn}__frequency"] for rn in REGIONS}


def analyze_associations(nominal, hfd):
    rows = []
    for metric in ["ze", "overlap_area"]:
        for mode in ["raw", "detrended"]:
            x = nominal[metric] if mode == "raw" else detrend(nominal[metric])
            for rn in REGIONS:
                y = hfd[rn] if mode == "raw" else detrend(hfd[rn])
                r, lo, hi, p = block_corr(x, y, seed=100 + len(rows))
                rows.append({"metric": metric, "mode": mode, "region": rn,
                             "r": r, "ci_low": lo, "ci_high": hi, "block_p": p})
    q = fdr_adjust([r["block_p"] for r in rows])
    for row, qq in zip(rows, q): row["fdr_q"] = qq
    frame = pd.DataFrame(rows)
    frame.to_csv(ASSOC_CSV, index=False)
    return frame


def threshold_sensitivity(z, hfd):
    rows = []
    for sl in SAH_LEVELS:
        for wl in WNP_LEVELS:
            for band in LAT_BANDS:
                ind = compute_indices(z["z200"], z["z500"], z["lats"], z["lons"], sl, wl, band)
                metrics = ["ze"] + (["overlap_area"] if band == LAT_BANDS[0] else [])
                for metric in metrics:
                    x = detrend(ind[metric])
                    for rn in REGIONS:
                        y = detrend(hfd[rn])
                        r = stats.pearsonr(x[np.isfinite(x) & np.isfinite(y)], y[np.isfinite(x) & np.isfinite(y)]).statistic
                        rows.append({"sah_level": sl, "wnp_level": wl,
                                     "lat_min": band[0], "lat_max": band[1],
                                     "metric": metric, "region": rn, "detrended_r": r})
    frame = pd.DataFrame(rows)
    frame.to_csv(SENS_CSV, index=False)
    return frame


def setup_map(ax):
    ax.set_extent(EXT, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F5F4F0")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#F0F4F8")
    ax.coastlines("50m", lw=.65, color="k", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=.35, edgecolor="k", zorder=5)
    ax.set_xticks(np.arange(75, 165, 15), crs=PROJ)
    ax.set_yticks([15, 25, 35, 45], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())


def plot_main(z, nominal, associations):
    cmap = mcolors.LinearSegmentedColormap.from_list("yr", ["#2166AC", "#92C5DE", "#FFFFFF", "#F4A582", "#B2182B"])
    norm = mcolors.TwoSlopeNorm(vmin=Y0, vcenter=2002, vmax=Y1)
    z2rm = np.empty_like(z["z200"]); z5rm = np.empty_like(z["z500"])
    for j in range(z2rm.shape[1]):
        z2rm[:, j] = pd.DataFrame(z["z200"][:, j]).rolling(5, center=True, min_periods=3).mean().values
        z5rm[:, j] = pd.DataFrame(z["z500"][:, j]).rolling(5, center=True, min_periods=3).mean().values

    fig = plt.figure(figsize=(16, 9.8))
    maps = fig.add_gridspec(1, 2, left=.065, right=.975, top=.965, bottom=.60, wspace=.14)
    lower = fig.add_gridspec(1, 2, left=.065, right=.975, top=.43, bottom=.09, wspace=.14)
    for col, (field, level, title) in enumerate([(z2rm, NOM_SAH, "(a) SAH boundary (Z200 = 12480 gpm; 5-yr mean)"),
                                                 (z5rm, NOM_WNP, "(b) WNPSH boundary (Z500 = 5880 gpm; 5-yr mean)")]):
        ax = fig.add_subplot(maps[0, col], projection=PROJ); setup_map(ax)
        for i, yr in enumerate(YEARS):
            ax.contour(z["lons"], z["lats"], field[i], levels=[level], colors=[cmap(norm(yr))],
                       linewidths=1.1, transform=PROJ, zorder=3)
        ax.contour(z["lons"], z["lats"], np.mean(field, axis=0), levels=[level], colors="k",
                   linewidths=2.6, transform=PROJ, zorder=7)
        ax.plot([70, 165], [33, 33], color="#444", lw=.8, ls="--", transform=PROJ)
        ax.set_title(title, loc="left", fontweight="bold", pad=4)
        loc = "upper right" if col == 0 else "upper left"
        ax.legend([Line2D([], [], color="k", lw=2.6), Line2D([], [], color=cmap(norm(Y0))), Line2D([], [], color=cmap(norm(Y1)))],
                  ["Climatology", str(Y0), str(Y1)], loc=loc, frameon=True, fontsize=11)
    cax = fig.add_axes([.25, .535, .50, .014])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label("Year", labelpad=1); cb.set_ticks(np.arange(1985, 2030, 10))

    nested = GridSpecFromSubplotSpec(2, 1, subplot_spec=lower[0, 0], height_ratios=[1, .62], hspace=.08)
    ax = fig.add_subplot(nested[0])
    ax.plot(YEARS, nominal["sah_east"], "-o", color="#D32F2F", ms=3, lw=1.5, label="SAH east")
    ax.plot(YEARS, nominal["wnp_west"], "-s", color="#1565C0", ms=3, lw=1.5, label="WNPSH west")
    ax.fill_between(YEARS, nominal["sah_east"], nominal["wnp_west"],
                    where=nominal["sah_east"] >= nominal["wnp_west"], color="#F4A261", alpha=.35)
    ax.set_ylim(180, 95); ax.set_ylabel("Longitude (°E)"); ax.set_xticklabels([])
    ax.set_title("(c) 1-D ZE and true 2-D overlap area", loc="left", fontweight="bold", pad=4)
    ax.legend(frameon=False, ncol=2, loc="lower left"); ax.grid(axis="y", lw=.3, alpha=.5); despine(ax)
    ax = fig.add_subplot(nested[1])
    for key, color, marker, label in [("ze", "#C62828", "o", "ZE"), ("overlap_area", "#7B4AB5", "s", "2-D overlap area")]:
        x = nominal[key]; zz = (x - np.nanmean(x)) / np.nanstd(x, ddof=1)
        ax.plot(YEARS, zz, color=color, marker=marker, ms=3, lw=1.4, label=label)
    ax.axhline(0, color="#777", lw=.7); ax.set_ylabel("Standardized"); ax.set_xlabel("Year")
    ax.legend(frameon=False, ncol=2, loc="upper left"); ax.grid(axis="y", lw=.3, alpha=.5); despine(ax)

    ax = fig.add_subplot(lower[0, 1])
    keys = [("ze", "raw", "#C62828", "ZE"), ("ze", "detrended", "#EF9A9A", "ZE (det.)"),
            ("overlap_area", "raw", "#6A3D9A", "2-D area"), ("overlap_area", "detrended", "#CAB2D6", "2-D area (det.)")]
    xpos = np.arange(3); width = .19
    for j, (metric, mode, color, label) in enumerate(keys):
        sub = associations[(associations.metric == metric) & (associations["mode"] == mode)].set_index("region").loc[REGIONS]
        vals = sub.r.values; lo = sub.ci_low.values; hi = sub.ci_high.values
        xx = xpos + (j - 1.5) * width
        ax.bar(xx, vals, width, color=color, edgecolor="#333", lw=.45, label=label)
        ax.errorbar(xx, vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor="#333", lw=.8, capsize=2)
        for k, row in enumerate(sub.itertuples()):
            if row.fdr_q < .05 and (row.ci_low > 0 or row.ci_high < 0):
                ax.text(xx[k], vals[k] + .045, "*", ha="center", fontweight="bold")
    ax.axhline(0, color="k", lw=.6); ax.set_ylim(-.45, 1.0)
    ax.set_xticks(xpos); ax.set_xticklabels(REGIONS)
    ax.set_ylabel("Block-bootstrap r (95% CI)")
    ax.set_title("(d) Overlap indices associated with HFD event frequency", loc="left", fontweight="bold", pad=4)
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=10)
    ax.grid(axis="y", lw=.3, alpha=.5); despine(ax)

    for ext in ["png", "pdf"]:
        out = QUALITY / f"Fig2_VOE_VON_Definition.{ext}"
        fig.savefig(out, dpi=450, bbox_inches="tight", pad_inches=.04, facecolor="white", transparent=False)
        print(f"Saved: {out}")
    plt.close(fig)


def plot_sensitivity(frame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, metric, title in zip(axes, ["ze", "overlap_area"], ["1-D ZE", "True 2-D overlap area"]):
        data = [frame[(frame.metric == metric) & (frame.region == rn)].detrended_r.values for rn in REGIONS]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False)
        for patch, color in zip(bp["boxes"], ["#777777", "#C83E4D", "#2F6FB0"]):
            patch.set_facecolor(color); patch.set_alpha(.45)
        for i, vals in enumerate(data, 1):
            ax.scatter(np.full(len(vals), i) + np.linspace(-.10, .10, len(vals)), vals, s=10, color="#333", alpha=.45)
        ax.axhline(0, color="k", lw=.6); ax.set_xticks([1, 2, 3]); ax.set_xticklabels(REGIONS)
        ax.set_title(title, fontweight="bold"); ax.grid(axis="y", lw=.3, alpha=.5); despine(ax)
    axes[0].set_ylabel("Detrended correlation with HFD event frequency")
    fig.suptitle("Sensitivity: 36 ZE definitions and 12 independent 2-D overlap definitions", fontweight="bold")
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        out = QUALITY / f"FigS2_ZE_Overlap_Sensitivity.{ext}"
        fig.savefig(out, dpi=350, bbox_inches="tight", facecolor="white", transparent=False)
        print(f"Saved: {out}")
    plt.close(fig)


def main():
    force = "--force" in sys.argv
    z = load_z_fields(force)
    nominal = compute_indices(z["z200"], z["z500"], z["lats"], z["lons"], NOM_SAH, NOM_WNP)
    hfd = load_hfd_frequency()
    associations = analyze_associations(nominal, hfd)
    sensitivity = threshold_sensitivity(z, hfd)
    plot_main(z, nominal, associations)
    plot_sensitivity(sensitivity)


if __name__ == "__main__":
    main()
