#!/usr/bin/env python3
"""Fig3 FINAL: VOE/VON (new definition) and HFD relationship.
VOE = freq_south33 (pentad count of overlap south of 33N)
VON = ov_north_115_145 (overlap northernmost latitude in 115-145E)
Row 1 (a,b): EOF3↔VOE, EOF2↔VON scatter
Row 2 (c,d,e): VOE vs SE China, VON vs Korea, VON vs Japan
Row 3 (f,g): Forest (VOE short/long, VON short/long) × 3 regions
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
from numpy.linalg import lstsq
from matplotlib.lines import Line2D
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

G = 9.80665; YEAR0 = 1982; YEAR1 = 2024
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
Z500_FILE = BASE + "/004.Teleconnection/data/ERA5-z500_pentad_19802025.nc"
HFD_FILE = BASE + "/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc"
OUTD = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
QUALITY_OUT = OUTD + "/FINAL_QUALITY"
SAH_TH = 12520; WNP_TH = 5880
years = np.arange(YEAR0, YEAR1 + 1); nt = len(years)
REGIONS = ["Mongolia", "SE China", "Korea", "Japan"]
HFD_R = {"Mongolia": {"lat": slice(42, 50), "lon": slice(85, 110)},
         "SE China": {"lat": slice(22, 32), "lon": slice(105, 122)},
         "Korea": {"lat": slice(33, 38), "lon": slice(125, 130)},
         "Japan": {"lat": slice(30, 40), "lon": slice(130, 142)}}


def roll_lon(da):
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da.sel(longitude=slice(-40, 180))

def find_north_bnd(z2, z5, lats, lons, lon_lo, lon_hi):
    lm = (lons >= lon_lo) & (lons <= lon_hi)
    ov = (z2[:, lm] >= SAH_TH) & (z5[:, lm] >= WNP_TH)
    if not ov.any(): return np.nan
    row_any = ov.any(axis=1); idx = np.where(row_any)[0]
    return lats[idx[0]] if len(idx) > 0 else np.nan

def find_zonal_boundary(z, threshold, lats, lons, lat_lo=30, lat_hi=40,
                        side="east", lon_lo=40, lon_hi=160):
    lm = (lats >= lat_lo) & (lats <= lat_hi)
    om = (lons >= lon_lo) & (lons <= lon_hi)
    mask = z[np.ix_(lm, om)] >= threshold
    ll = lons[om]
    bounds = []
    for row in mask:
        ii = np.where(row)[0]
        if len(ii):
            bounds.append(ll[ii[-1] if side == "east" else ii[0]])
    return np.nanmean(bounds) if bounds else np.nan

def compute_event_durations(act):
    d = np.diff(np.concatenate(([0], act.astype(int), [0])))
    return np.where(d == -1)[0] - np.where(d == 1)[0]

def detrend(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)

def run_regression(idx_v, hfd_v, years):
    df = pd.DataFrame({"idx": idx_v, "hfd": hfd_v, "year": years}).dropna()
    if len(df) < 10: return np.nan, np.nan, np.nan, np.nan, np.nan
    tr = ((df.year - df.year.mean()) / df.year.std()).values
    X = np.column_stack([np.ones(len(df)), df.idx.values, tr])
    y = df.hfd.values
    try:
        beta = lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta; n, k = X.shape
        mse = np.sum(resid**2) / (n - k)
        se = np.sqrt(mse * np.linalg.inv(X.T @ X)[1, 1])
        t_stat = beta[1] / se
        p_val = 2 * (1 - stats.t.cdf(abs(t_stat), n - k))
        return beta[1], beta[1] - 1.96*se, beta[1] + 1.96*se, t_stat, p_val
    except Exception:
        return np.nan, np.nan, np.nan, np.nan, np.nan


def main():
    # ---- Compute VOE/VON (new definition) ----
    print("Computing VOE/VON...", flush=True)
    voe_ann, von_ann = [], []
    for year in years:
        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        data = roll_lon(ds["z"].sel(level=[200, 500], latitude=slice(60, 10),
                                     time=slice(f"{year}-07-01", f"{year}-08-31")).load())
        ds.close()
        ld = data.latitude.values; lo = data.longitude.values
        td = pd.to_datetime(data.time.values)
        yr_voe_vals, yr_von = [], []
        ps = pd.Timestamp(f"{year}-07-01")
        while ps <= pd.Timestamp(f"{year}-08-26"):
            pe = ps + pd.Timedelta(days=4)
            m = (td >= ps) & (td <= pe)
            if m.sum() == 0: ps += pd.Timedelta(days=5); continue
            p = data.isel(time=m).mean("time")
            z2 = (p.sel(level=200) / G).values; z5 = (p.sel(level=500) / G).values
            # VOE: SAH east boundary minus WNPSH west boundary (30-40N).
            sah_east = find_zonal_boundary(z2, SAH_TH, ld, lo, side="east",
                                           lon_lo=40, lon_hi=160)
            wnp_west = find_zonal_boundary(z5, WNP_TH, ld, lo, side="west",
                                           lon_lo=90, lon_hi=160)
            yr_voe_vals.append(sah_east - wnp_west
                               if np.isfinite(sah_east) and np.isfinite(wnp_west)
                               else np.nan)
            # VON: overlap northernmost in 115-145E
            yr_von.append(find_north_bnd(z2, z5, ld, lo, 115, 145))
            ps += pd.Timedelta(days=5)
        voe_ann.append(np.nanmean(yr_voe_vals) if yr_voe_vals else np.nan)
        valid = [v for v in yr_von if np.isfinite(v)]
        von_ann.append(np.nanmean(yr_von) if valid else np.nan)
    voe_ann = np.array(voe_ann); von_ann = np.array(von_ann)

    # ---- EOF PCs ----
    print("Computing EOF PCs...", flush=True)
    ds = xr.open_dataset(Z500_FILE)
    z = (ds.z.sel(time=slice(f"{YEAR0}", f"{YEAR1}"), lat=slice(15, 60), lon=slice(90, 150)) / G).load()
    ds.close()
    t = pd.to_datetime(z.time.values); ja = (t.month >= 7) & (t.month <= 8)
    ann_z = z.isel(time=ja).groupby("time.year").mean("time").sel(year=slice(YEAR0, YEAR1))
    lats_e, lons_e = ann_z.lat.values, ann_z.lon.values
    ny, nx = len(lats_e), len(lons_e)
    x = ann_z.values.astype(float); clim = np.nanmean(x, axis=0); anom = x - clim
    for j in range(ny):
        for i in range(nx):
            y = anom[:, j, i]; m = np.isfinite(y)
            if m.sum() >= 3:
                sl, ic, *_ = stats.linregress(years[m], y[m])
                anom[m, j, i] = y[m] - (sl * years[m] + ic)
    flat = anom.reshape(nt, ny * nx); valid = np.isfinite(flat).all(axis=0)
    w = np.sqrt(np.cos(np.deg2rad(lats_e)))[:, None] * np.ones((ny, nx))
    xw = flat[:, valid] * w.reshape(ny * nx)[valid][None, :]; xw -= xw.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(xw, full_matrices=False)
    pcs = []
    for k in range(3):
        pc = u[:, k] * s[k]; pc = (pc - pc.mean()) / pc.std(ddof=1)
        pat = np.full(ny * nx, np.nan)
        for idx in np.where(valid)[0]:
            sl, *_ = stats.linregress(pc, flat[:, idx]); pat[idx] = sl
        pat = pat.reshape(ny, nx)
        anchor = pat[(lats_e >= 33) & (lats_e <= 43)][:, (lons_e >= 115) & (lons_e <= 145)]
        if np.nanmean(anchor) < 0: pc *= -1
        pcs.append(pc)

    # ---- HFD ----
    print("Loading HFD...", flush=True)
    ds = xr.open_dataset(HFD_FILE)
    hfd = ds["HFD"].sel(time=slice(f"{YEAR0}", f"{YEAR1}")).load(); ds.close()
    times = pd.to_datetime(hfd.time.values); ja2 = (times.month >= 7) & (times.month <= 8)
    hfd_ja = hfd.isel(time=ja2); ja_t = times[ja2]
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

    voe_dt = detrend(years, voe_ann)
    von_dt = detrend(years, von_ann)

    # ---- PLOT: 3 rows ----
    print("Plotting...", flush=True)
    fig = plt.figure(figsize=(18, 16))
    gs = fig.add_gridspec(3, 3, left=0.06, right=0.98, top=0.97, bottom=0.04,
                          hspace=0.35, wspace=0.28)

    def draw_scatter(ax, x, y, years_arr, col, xlabel, ylabel, title_str, idx_tag):
        m = np.isfinite(x) & np.isfinite(y)
        x_dt = detrend(years_arr[m], x[m]); y_dt = detrend(years_arr[m], y[m])
        r, p = stats.pearsonr(x_dt, y_dt)
        sc = ax.scatter(x_dt, y_dt, c=years_arr[m], cmap="RdYlBu_r",
                        s=42, edgecolors="white", linewidth=0.5, vmin=YEAR0, vmax=YEAR1, zorder=3)
        sl, ic, *_ = stats.linregress(x_dt, y_dt)
        xl = np.linspace(x_dt.min(), x_dt.max(), 50)
        ax.plot(xl, sl * xl + ic, color=col, lw=2, alpha=0.8, zorder=2)
        n = len(x_dt); yp = sl * x_dt + ic
        ser = np.sqrt(np.sum((y_dt - yp)**2) / (n - 2)); xm = x_dt.mean()
        ci = 1.96 * ser * np.sqrt(1/n + (xl - xm)**2 / np.sum((x_dt - xm)**2))
        ax.fill_between(xl, sl*xl+ic-ci, sl*xl+ic+ci, color=col, alpha=0.12, zorder=1)
        ax.axhline(0, color="#bbb", lw=0.65); ax.axvline(0, color="#bbb", lw=0.65)
        ax.text(0.04, 0.96, f"r = {r:+.3f}{sig_stars(p)}\np = {p:.4f}",
                transform=ax.transAxes, fontsize=14, va="top", color=col, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, boxstyle="round,pad=0.18"))
        ax.text(0.96, 0.04, idx_tag, transform=ax.transAxes, fontsize=12,
                ha="right", va="bottom", color="#555", style="italic",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, boxstyle="round,pad=0.18"))
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.set_title(title_str, loc="left", fontweight="bold", pad=5)
        ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65); despine(ax)
        return sc

    # Row 1: EOF ↔ VOE/VON
    ax = fig.add_subplot(gs[0, 0])
    m_voe = np.isfinite(voe_dt)
    draw_scatter(ax, pcs[2][m_voe], voe_ann[m_voe], years[m_voe], C_SE,
                 "EOF3 PC (detrended)", "VOE (zonal overlap width, \u00b0lon)",
                 "(a) EOF3 \u2194 VOE", "EOF3\u2194VOE")

    ax = fig.add_subplot(gs[0, 1])
    m_von = np.isfinite(von_dt)
    sc = draw_scatter(ax, pcs[1][m_von], von_ann[m_von], years[m_von], C_KR,
                      "EOF2 PC (detrended)", "VON (\u00b0N)",
                      "(b) EOF2 \u2194 VON", "EOF2\u2194VON")
    cb = plt.colorbar(sc, ax=ax, orientation="vertical", pad=0.02, shrink=0.82)
    cb.set_label("Year", fontsize=14); cb.ax.tick_params(labelsize=14)
    cb.outline.set_linewidth(0.45)

    # Row 1, col 3: VOE-VON independence
    ax = fig.add_subplot(gs[0, 2])
    m_both = np.isfinite(voe_dt) & np.isfinite(von_dt)
    r_vv, p_vv = stats.pearsonr(voe_dt[m_both], von_dt[m_both])
    ax.scatter(voe_dt[m_both], von_dt[m_both], c=years[m_both], cmap="RdYlBu_r",
               s=42, edgecolors="white", linewidth=0.5, vmin=YEAR0, vmax=YEAR1)
    ax.axhline(0, color="#bbb", lw=0.65); ax.axvline(0, color="#bbb", lw=0.65)
    ax.text(0.04, 0.96, f"r = {r_vv:+.3f}\np = {p_vv:.4f}\n(independent)",
            transform=ax.transAxes, fontsize=14, va="top", color="#555", fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, boxstyle="round,pad=0.18"))
    ax.set_xlabel("VOE (detrended)"); ax.set_ylabel("VON (detrended)")
    ax.set_title("(c) VOE vs VON independence", loc="left", fontweight="bold", pad=5)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65); despine(ax)

    # Row 2: VOE/VON vs HFD
    scatter_cfg = [
        ("SE China", voe_ann, "VOE (zonal overlap width, \u00b0lon)", "VOE", C_SE, "(d)"),
        ("Korea", von_ann, "VON (\u00b0N, detrended)", "VON", C_KR, "(e)"),
        ("Japan", von_ann, "VON (\u00b0N, detrended)", "VON", C_JP, "(f)"),
    ]
    for ci, (rn, idx_v, xlabel, tag, col, lab) in enumerate(scatter_cfg):
        ax = fig.add_subplot(gs[1, ci])
        draw_scatter(ax, idx_v, hfd_total[rn], years, col,
                     xlabel, "HFD Frequency (detrended)",
                     f"{lab} {rn}", tag)

    # Row 3: Forest plots
    mk_map = {"Short": "o", "Long": "s"}
    forest_cfg = [
        ("(g) VOE (SAH east - WNPSH west, 30-40\u00b0N)", voe_ann),
        ("(h) VON (overlap northward extent)", von_ann),
    ]
    gs_bot = gs[2, :].subgridspec(1, 2, wspace=0.30)

    for fi, (title, idx_v) in enumerate(forest_cfg):
        ax = fig.add_subplot(gs_bot[0, fi])
        y_pos = 0; yticks = []; ylabels = []
        for rn in REGIONS:
            for metric, hfd_data in [("Short", hfd_short), ("Long", hfd_long)]:
                b, lo, hi, t, p = run_regression(idx_v, hfd_data[rn], years)
                c = RC[rn]; mk = mk_map[metric]
                if np.isnan(b):
                    ax.text(0, y_pos, "  n/a", fontsize=14, va="center", color="#999")
                else:
                    sig = lo > 0 or hi < 0
                    fc = c if sig else "white"
                    ax.errorbar(b, y_pos, xerr=[[b-lo], [hi-b]],
                                fmt=mk, color=c, mfc=fc, mec=c, mew=1.5,
                                ms=9, capsize=5, elinewidth=2, zorder=3)
                    pstr = sig_stars(p)
                    xtext = hi + abs(hi - lo) * 0.12
                    ax.text(xtext, y_pos, f" t={t:+.1f}{pstr}",
                            fontsize=14, va="center", color=c, fontweight="bold")
                yticks.append(y_pos); ylabels.append(f"{rn}\n({metric.lower()})")
                y_pos += 1
            y_pos += 0.4
        ax.axvline(0, color="k", lw=1, ls="--", zorder=1)
        ax.set_yticks(yticks); ax.set_yticklabels(ylabels, fontsize=14)
        ax.invert_yaxis()
        ax.set_xlabel(r"$\beta_{\mathrm{index}}$ (trend-controlled)")
        ax.set_title(title, loc="left", fontweight="bold", pad=5)
        ax.grid(axis="x", color="#D0D0D0", lw=0.35, alpha=0.65)
        leg_h = [Line2D([0], [0], marker="o", color="k", mfc="k", mec="k", ms=7, lw=0,
                         label=r"Short ($\leq$3 pent.)"),
                 Line2D([0], [0], marker="s", color="k", mfc="k", mec="k", ms=7, lw=0,
                         label=r"Long ($\geq$4 pent.)")]
        ax.legend(handles=leg_h, fontsize=14, loc="lower right", frameon=False, handlelength=1.2)
        despine(ax)

    for ext in ["png", "pdf"]:
        p = f"{QUALITY_OUT}/Fig4_VOE_VON_HFD_Relationship.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
