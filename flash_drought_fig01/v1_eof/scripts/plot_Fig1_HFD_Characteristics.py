#!/usr/bin/env python3
"""Fig1: HFD trend map + regional time series + fixed-half P1/P2 box."""
import os
os.environ["OMP_NUM_THREADS"]="2"
os.environ["MKL_NUM_THREADS"]="2"
os.environ["OPENBLAS_NUM_THREADS"]="2"

import warnings; warnings.filterwarnings("ignore")
import sys
sys.path.insert(0,"/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np, pandas as pd, xarray as xr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import cartopy.crs as ccrs
MAP_PROJ = ccrs.PlateCarree()
DATA_CRS = ccrs.PlateCarree()
from scipy import stats
from scipy.stats import mannwhitneyu
from fig_style_refined import *

apply_style()
plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 14,
    "axes.titlesize": 15,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "axes.labelpad": 10,
})

# Stronger, less ambiguous period/region colors for dense panels.
C_P1 = "#1F77B4"
C_P2 = "#D62728"
C_CP = "#F28E2B"

def make_centered_brbg():
    brown = plt.cm.BrBG(np.linspace(0.02, 0.43, 56))
    white = np.ones((12, 4))
    green = plt.cm.BrBG(np.linspace(0.57, 0.98, 56))
    return mcolors.LinearSegmentedColormap.from_list(
        "centered_brbg", np.vstack([brown, white, green])
    )

CMAP_SM_CENTERED = make_centered_brbg()

BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
HFD_FILE = f"{BASE}/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc"
SM_FILE = "/data1/backup/ChanhyukChoi/005.ERA5-land/pentad/ERA5-Land_swvl_pentad_19802025.nc"
OUTDIR = f"{BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
QUALITY_OUT = OUTDIR + "/FINAL_QUALITY"

YEAR0, YEAR1 = 1982, 2025

REGION_ORDER = ["Mongolia", "S. China", "Korea-Japan"]
REGIONS = {"Mongolia":    {"lat": slice(38,50), "lon": slice(80,115)},
           "S. China":     {"lat": slice(20,35), "lon": slice(95,122)},
           "Korea-Japan": {"lat": slice(30,40), "lon": slice(125,142)}}
EA = {"lat": slice(20,55), "lon": slice(90,145)}


def add_boxes_emphasized(ax, linewidth=1.25):
    """Draw the analysis boxes slightly heavier than other map boundaries."""
    for _, (lon, lat, _) in REGION_BOXES.items():
        ax.plot([lon[0], lon[1], lon[1], lon[0], lon[0]],
                [lat[0], lat[0], lat[1], lat[1], lat[0]],
                color="black", lw=linewidth, transform=DATA_CRS, zorder=10)


def main():
    print("Loading HFD...", flush=True)
    ds = xr.open_dataset(HFD_FILE)
    hfd = ds["HFD"].sel(time=slice(f"{YEAR0}", f"{YEAR1}")).load()
    ds.close()
    times = pd.to_datetime(hfd.time.values)
    ja = (times.month >= 7) & (times.month <= 8)
    hfd_ja = hfd.isel(time=ja)
    lats, lons = hfd_ja.lat.values, hfd_ja.lon.values
    years = np.arange(YEAR0, YEAR1+1)
    ny, nx = len(lats), len(lons)

    # Annual grid metrics
    print("Computing annual metrics...", flush=True)
    freq_ann = np.zeros((len(years), ny, nx))
    dur_ann = np.zeros((len(years), ny, nx))
    for i, y in enumerate(years):
        arr = hfd_ja.isel(time=times[ja].year == y).values
        act = arr > 0.5
        ons = act.copy(); ons[1:] = act[1:] & ~act[:-1]
        freq_ann[i] = ons.sum(0)
        dur_ann[i] = act.sum(0)

    # Trends per grid
    def trend_grid(data):
        tr = np.full((ny,nx), np.nan); pv = np.full_like(tr, np.nan)
        for j in range(ny):
            for i in range(nx):
                y_ = data[:,j,i]
                if np.all(y_==0) or np.all(np.isnan(y_)):
                    tr[j,i], pv[j,i] = 0, 1; continue
                m = np.isfinite(y_)
                if m.sum() < 5:
                    tr[j,i], pv[j,i] = 0, 1; continue
                s,_,_,p,_ = stats.linregress(years[m], y_[m])
                tr[j,i], pv[j,i] = s*10, p
        return tr, pv

    ft, fp = trend_grid(freq_ann)
    dt, dp = trend_grid(dur_ann)

    # Load SM for intensity (root-zone: swvl1+swvl2+swvl3)
    print("Loading SM...", flush=True)
    sm_ds = xr.open_dataset(SM_FILE)
    if "swvl2" in sm_ds:
        sm_raw = (sm_ds.swvl1 + sm_ds.swvl2 + sm_ds.swvl3).sel(time=slice(f"{YEAR0}",f"{YEAR1}")).load()
    else:
        sm_raw = sm_ds.swvl1.sel(time=slice(f"{YEAR0}",f"{YEAR1}")).load()
    sm_ds.close()
    sm_regrid = sm_raw.interp(lat=lats, lon=lons, method="nearest")
    sm_t = pd.to_datetime(sm_regrid.time.values)
    sm_ja_mask = (sm_t.month >= 7) & (sm_t.month <= 8)
    sm_ja = sm_regrid.isel(time=sm_ja_mask)
    sm_clim = sm_ja.mean("time").values  # climatological JA mean

    # Intensity: accumulated SM anomaly over all HFD-active pentads.
    # A year without HFD activity has zero accumulation at that grid cell.
    int_ann = np.zeros_like(freq_ann)
    for i, y in enumerate(years):
        act = (hfd_ja.isel(time=times[ja].year == y).values > 0.5)
        sm_yr = sm_ja.isel(time=sm_t[sm_ja_mask].year == y).values
        nt = min(act.shape[0], sm_yr.shape[0])
        if nt > 0 and act[:nt].any():
            sm_anom_active = np.where(act[:nt], sm_yr[:nt] - sm_clim, 0.0)
            int_ann[i] = np.nansum(sm_anom_active, axis=0)

    it, ip = trend_grid(int_ann)

    # Regional time series
    reg = {}
    for rn, bx in {**REGIONS, "EA": EA}.items():
        h = hfd_ja.sel(lat=bx["lat"], lon=bx["lon"])
        s = sm_ja.sel(lat=bx["lat"], lon=bx["lon"])
        s_clim = s.mean("time").values
        f_, d_, i_ = [], [], []
        for y in years:
            v = h.isel(time=times[ja].year == y).values
            act = v > 0.5
            ons = act.copy(); ons[1:] = act[1:] & ~act[:-1]
            f_.append(ons.sum(0).mean())
            d_.append(act.sum(0).mean())
            sv = s.isel(time=sm_t[sm_ja_mask].year == y).values
            nt = min(sv.shape[0], act.shape[0])
            if nt > 0 and act[:nt].any():
                sm_anom_active = np.where(act[:nt], sv[:nt] - s_clim, 0.0)
                # Spatial mean of grid-cell HFD-period accumulations.
                i_.append(np.nanmean(np.nansum(sm_anom_active, axis=0)))
            else:
                i_.append(0.0)
        reg[rn] = {"freq": np.array(f_), "dur": np.array(d_), "intensity": np.array(i_)}

    # Fixed equal-length periods across every metric and region.
    split_index = len(years) // 2
    p1_end = int(years[split_index - 1])
    p2_start = int(years[split_index])
    p1_mask = years <= p1_end
    p2_mask = years >= p2_start
    print(f"Fixed P1/P2 periods: {YEAR0}-{p1_end} / {p2_start}-{YEAR1}", flush=True)
    # ============================================================
    # PLOT
    # ============================================================
    print("Plotting...", flush=True)
    fig = plt.figure(figsize=(19, 15.2))
    gs = fig.add_gridspec(3, 3, left=0.045, right=0.992, top=0.975, bottom=0.060,
                          hspace=0.42, wspace=0.20,
                          width_ratios=[1.8, 1.5, 0.5])

    int_vmax = max(0.05, np.ceil(np.nanpercentile(np.abs(it), 98) * 100) / 100)
    print(f"Accumulated-intensity trend color limit: +/-{int_vmax:.3f}", flush=True)
    configs = [
        (ft, fp, "freq", 0.5, "Frequency", "grid$^{-1}$", "events/decade", "(a)", "(b)", "(c)"),
        (dt, dp, "dur",  1.0, "Duration",  "grid$^{-1}$", "pentads/decade", "(d)", "(e)", "(f)"),
        (it, ip, "intensity", int_vmax, "Accumulated intensity",
         "m$^3$ m$^{-3}$ pentad", "m$^3$ m$^{-3}$ pentad/decade",
         "(g)", "(h)", "(i)"),
    ]

    for row, (trend, pval, key, vmax, title, unit, cb_unit, lab_map, lab_ts, lab_box) in enumerate(configs):
        # ---- (a/d) Trend map ----
        ax = fig.add_subplot(gs[row, 0], projection=MAP_PROJ)
        ax.set_extent([65, 148, 15, 62], crs=DATA_CRS)
        ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED")
        ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
        ax.coastlines("50m", lw=0.55, color="#333")
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.25, edgecolor="#777")
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#CCC", alpha=0.5, linestyle="--",
                          x_inline=False, y_inline=False)
        gl.top_labels = False; gl.right_labels = False
        gl.xlabel_style = {"size": 10}; gl.ylabel_style = {"size": 10}
        # ax.set_aspect("auto")  # keep natural aspect
        ax.tick_params(labelsize=14, length=4, width=0.8, pad=4)
        levels = np.linspace(-vmax, vmax, 17)
        cmap = CMAP_SM_CENTERED if key == "intensity" else CMAP_DIV
        cf = ax.contourf(lons, lats, trend, levels=levels, cmap=cmap,
                         transform=PROJ, extend="both", zorder=2)
        # Hatching p<0.05
        sig = (pval < 0.05).astype(float)
        ax.contourf(lons, lats, sig, levels=[0.5, 1.5], colors="none",
                    hatches=["/////"], transform=PROJ, zorder=3)
        ax.coastlines("50m", linewidth=0.65, color="#222222", zorder=8)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.62,
                       edgecolor="#222222", zorder=9)
        add_boxes_emphasized(ax)
        ax.set_title(f"{lab_map} {title} trend", loc="left", fontweight="bold", pad=4)
        cax = inset_axes(
            ax, width="80%", height="3.4%", loc="lower center",
            bbox_to_anchor=(0.0, -0.128, 1.0, 1.0),
            bbox_transform=ax.transAxes, borderpad=0,
        )
        cb = fig.colorbar(cf, cax=cax, orientation="horizontal",
                          extend="both", extendrect=True)
        if key == "intensity":
            cb.set_ticks([-vmax, 0, vmax])
            cb.ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
        else:
            cb.set_ticks(np.linspace(-vmax, vmax, 5))
        cb.set_label(cb_unit, fontsize=14, labelpad=1.0)
        cb.ax.tick_params(labelsize=14, length=3, width=0.7)
        cb.outline.set_linewidth(0.45)

        # ---- (b/e/h) Annual bars as four regional small multiples ----
        ts_spec = gs[row, 1].subgridspec(3, 1, hspace=0.12)
        ts_axes = []
        for ir, rn in enumerate(REGION_ORDER):
            ax2 = fig.add_subplot(ts_spec[ir, 0],
                                  sharex=ts_axes[0] if ts_axes else None)
            ts_axes.append(ax2)
            vals = reg[rn][key]
            valid = np.isfinite(vals)
            col = RC[rn]

            ax2.bar(years[valid], vals[valid], width=0.78,
                    color=col, alpha=0.72, edgecolor="none", zorder=2)
            ax2.axhline(0, color="#7A7A7A", lw=0.55, zorder=1)
            ax2.axvline(p1_end + 0.5, color="#777777", lw=0.85,
                        ls="--", alpha=0.80, zorder=4)

            sl, ic, r, p_tr, _ = stats.linregress(years[valid], vals[valid])
            ax2.plot(years, sl * years + ic, color="#111111",
                     lw=1.15, ls="--", zorder=5)

            # Reserve a clean header band above the bars for annotations.
            ymin_ts, ymax_ts = ax2.get_ylim()
            span_ts = max(ymax_ts - ymin_ts, 1e-6)
            ax2.set_ylim(ymin_ts - 0.02 * span_ts, ymax_ts + 0.27 * span_ts)
            p_star = "***" if p_tr < 0.001 else "**" if p_tr < 0.01 else "*" if p_tr < 0.05 else ""
            header_box = dict(facecolor="white", edgecolor="none", alpha=0.88,
                              boxstyle="square,pad=0.08")
            ax2.text(0.008, 0.965, rn, transform=ax2.transAxes,
                     color=col, fontsize=14, fontweight="bold",
                     bbox=header_box,
                     ha="left", va="top")
            ax2.text(0.992, 0.965,
                     f"{sl*10:+.2f}/dec{p_star}",
                     transform=ax2.transAxes, color="#333333",
                     fontsize=14, bbox=header_box,
                     ha="right", va="top")

            ax2.set_xlim(years[0] - 1.0, years[-1] + 1.0)
            ax2.grid(axis="y", color="#D0D0D0", lw=0.32, alpha=0.55)
            ax2.yaxis.set_major_locator(mticker.MaxNLocator(nbins=3))
            ax2.tick_params(axis="both", labelsize=14, length=2.2,
                            width=0.55, pad=1.5)
            if ir < len(REGION_ORDER)-1:
                ax2.tick_params(labelbottom=False)
            else:
                ax2.set_xticks([1985, 1995, 2005, 2015, 2025])
                ax2.set_xlabel("Year", fontsize=14, labelpad=1)
            if ir == 0:
                ax2.set_title(f"{lab_ts} {title} annual series", loc="left",
                              fontweight="bold", fontsize=14, pad=5)
            despine(ax2)

        # One shared y label for the four regional panels.
        top = ts_axes[0].get_position().y1
        bottom = ts_axes[-1].get_position().y0
        left = ts_axes[0].get_position().x0
        # fig.text(left - 0.026, (top + bottom) / 2,
#                  f"{title} ({unit})", rotation=90,
#                  ha="center", va="center", fontsize=14)

        # ---- (c/f) Regional P1 vs P2 box ----
        ax3 = fig.add_subplot(gs[row, 2])
        rnames = REGION_ORDER
        n_reg = len(rnames)
        rng = np.random.default_rng(42 + row)
        all_box_vals = []
        sig_ypos = []

        for ir, rn in enumerate(rnames):
            vals = reg[rn][key]
            p1v = vals[p1_mask]
            p2v = vals[p2_mask]
            p1v = p1v[np.isfinite(p1v)]
            p2v = p2v[np.isfinite(p2v)]
            if len(p1v) == 0 or len(p2v) == 0:
                continue
            all_box_vals.extend([p1v, p2v])
            col = RC[rn]

            pos_p1 = ir * 2.0
            pos_p2 = ir * 2.0 + 0.7

            bp1 = ax3.boxplot([p1v], positions=[pos_p1], widths=0.55,
                              patch_artist=True, showfliers=False,
                              medianprops=dict(color="k", lw=1.1),
                              whiskerprops=dict(color="#333", lw=0.75),
                              capprops=dict(color="#333", lw=0.75))
            bp1["boxes"][0].set(facecolor=C_P1, edgecolor="black", alpha=0.34, lw=0.95)

            bp2 = ax3.boxplot([p2v], positions=[pos_p2], widths=0.55,
                              patch_artist=True, showfliers=False,
                              medianprops=dict(color="k", lw=1.1),
                              whiskerprops=dict(color="#333", lw=0.75),
                              capprops=dict(color="#333", lw=0.75))
            bp2["boxes"][0].set(facecolor=C_P2, edgecolor="black", alpha=0.42, lw=0.95)

            # Jittered dots
            for pos, v_, c_ in [(pos_p1, p1v, C_P1), (pos_p2, p2v, C_P2)]:
                jit = rng.normal(0, 0.055, len(v_))
                ax3.scatter(np.full(len(v_), pos)+jit, v_, s=10, color=c_,
                            alpha=0.7, edgecolor="white", linewidth=0.3, zorder=4)

            # Significance
            _, p_mw = mannwhitneyu(p1v, p2v, alternative="two-sided")
            local_min = min(p1v.min(), p2v.min())
            local_max = max(p1v.max(), p2v.max())
            local_rng = max(local_max - local_min, 1e-6)
            y_top = local_max + local_rng * 0.16
            sig_ypos.append(y_top)
            mid = (pos_p1 + pos_p2) / 2
            ax3.text(mid, y_top, sig_label(p_mw), ha="center", va="bottom",
                     fontsize=14, fontweight="bold")

        xticks = [(ir*2.0 + 0.35) for ir in range(n_reg)]
        xlabels = [rn.replace("Mongolia","Mon.").replace("S. China","S\nChina").replace("Korea-Japan","Korea-\nJapan")
                   for rn in rnames]
        ax3.set_xticks(xticks)
        ax3.set_xticklabels(xlabels, fontsize=14)
        ax3.set_title(
            f"{lab_box} P1 vs P2",
            loc="left", fontweight="bold", fontsize=15, pad=5)
        ax3.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
        if all_box_vals:
            all_concat = np.concatenate(all_box_vals)
            ymin = np.nanmin(all_concat)
            ymax = max(np.nanmax(all_concat), max(sig_ypos) if sig_ypos else np.nanmax(all_concat))
            yrange = max(ymax - ymin, 1e-6)
            ax3.set_ylim(ymin - yrange * 0.08, ymax + yrange * 0.15)
        despine(ax3)

    for ext in ["png", "pdf"]:
        path = f"{QUALITY_OUT}/Fig1_HFD_Characteristics_JA.{ext}"
        fig.savefig(path, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
