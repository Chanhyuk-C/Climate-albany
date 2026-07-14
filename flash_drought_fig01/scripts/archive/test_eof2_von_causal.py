#!/usr/bin/env python3
"""Causal test: EOF2 → VON or VON → EOF2?
Monthly EOF2 projection vs JA VON north lead-lag + partial correlation.
Outputs figure with results.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fig_style_refined import apply_style, despine
import warnings; warnings.filterwarnings("ignore")

apply_style()
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15,
                     "xtick.labelsize": 14, "ytick.labelsize": 14})

G = 9.80665
YEAR0, YEAR1 = 1982, 2024
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
Z500_FILE = BASE + "/004.Teleconnection/data/ERA5-z500_pentad_19802025.nc"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
OUTD = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
QUALITY_OUT = OUTD + "/FINAL_QUALITY"
SAH_TH, WNP_TH = 12520, 5880
VON_W, VON_E = 115, 145
EOF_DOMAIN = [90, 150, 15, 60]
years = np.arange(YEAR0, YEAR1 + 1)


def roll_lon(da):
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da.sel(longitude=slice(-80, 180))


def detrend(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)


def main():
    # ---- EOF2 from JA annual ----
    print("1. EOF2 pattern...", flush=True)
    ds = xr.open_dataset(Z500_FILE)
    z = (ds.z.sel(time=slice(f"{YEAR0}", f"{YEAR1}"),
                  lat=slice(EOF_DOMAIN[2], EOF_DOMAIN[3]),
                  lon=slice(EOF_DOMAIN[0], EOF_DOMAIN[1])) / G).load()
    ds.close()
    t = pd.to_datetime(z.time.values)
    ja = (t.month >= 7) & (t.month <= 8)
    annual = z.isel(time=ja).groupby("time.year").mean("time").sel(year=slice(YEAR0, YEAR1))
    lats, lons = annual.lat.values, annual.lon.values
    ny, nx = len(lats), len(lons)
    x_ann = annual.values.astype(float)
    clim_ja = np.nanmean(x_ann, axis=0)
    anom_ann = x_ann - clim_ja
    nt = len(years)
    for j in range(ny):
        for i in range(nx):
            y = anom_ann[:, j, i]; m = np.isfinite(y)
            if m.sum() >= 3:
                sl, ic, *_ = stats.linregress(years[m], y[m])
                anom_ann[m, j, i] = y[m] - (sl * years[m] + ic)

    flat = anom_ann.reshape(nt, ny * nx)
    valid = np.isfinite(flat).all(axis=0)
    weights = np.sqrt(np.cos(np.deg2rad(lats)))[:, None] * np.ones((ny, nx))
    wflat = weights.reshape(ny * nx)
    xw = flat[:, valid] * wflat[valid][None, :]
    xw -= xw.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(xw, full_matrices=False)

    eof2_vec = vt[1, :]
    pc2_ja = u[:, 1] * s[1]
    pc2_ja = (pc2_ja - pc2_ja.mean()) / pc2_ja.std(ddof=1)
    # Sign
    pat = np.full(ny * nx, np.nan)
    for idx in np.where(valid)[0]:
        sl, *_ = stats.linregress(pc2_ja, flat[:, idx])
        pat[idx] = sl
    pat = pat.reshape(ny, nx)
    anchor = pat[(lats >= 33) & (lats <= 43)][:, (lons >= 115) & (lons <= 145)]
    sign = 1 if np.nanmean(anchor) >= 0 else -1
    eof2_vec *= sign; pc2_ja *= sign

    # ---- Monthly EOF2 projection ----
    print("2. Monthly projections...", flush=True)
    mon_clim = {}
    for mon in range(1, 13):
        fields = []
        for yr in years:
            sel_t = z.sel(time=slice(f"{yr}-{mon:02d}-01", f"{yr}-{mon:02d}-28"))
            if len(sel_t.time) > 0:
                fields.append(sel_t.mean("time").values)
        if fields:
            mon_clim[mon] = np.nanmean(fields, axis=0)

    eof2_monthly = {mon: [] for mon in range(1, 13)}
    for yr in years:
        for mon in range(1, 13):
            sel_t = z.sel(time=slice(f"{yr}-{mon:02d}-01", f"{yr}-{mon:02d}-28"))
            if len(sel_t.time) == 0:
                eof2_monthly[mon].append(np.nan); continue
            field = sel_t.mean("time").values
            anom = field - mon_clim.get(mon, clim_ja)
            flat_f = anom.reshape(ny * nx)
            if np.all(np.isfinite(flat_f[valid])):
                proj = np.sum(flat_f[valid] * wflat[valid] * eof2_vec)
                eof2_monthly[mon].append(proj)
            else:
                eof2_monthly[mon].append(np.nan)

    for mon in range(1, 13):
        arr = np.array(eof2_monthly[mon])
        arr = (arr - np.nanmean(arr)) / np.nanstd(arr)
        eof2_monthly[mon] = arr

    # ---- VON ----
    print("3. VON...", flush=True)
    von_north = []
    for year in years:
        ds2 = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        data = roll_lon(ds2["z"].sel(level=[200, 500], latitude=slice(80, 5),
                                      time=slice(f"{year}-07-01", f"{year}-08-31")).load())
        ds2.close()
        lats_d = data.latitude.values; lons_d = data.longitude.values
        td = pd.to_datetime(data.time.values)
        yr_von = []
        ps = pd.Timestamp(f"{year}-07-01")
        while ps <= pd.Timestamp(f"{year}-08-26"):
            pe = ps + pd.Timedelta(days=4)
            m = (td >= ps) & (td <= pe)
            if m.sum() == 0:
                ps += pd.Timedelta(days=5); continue
            p = data.isel(time=m).mean("time")
            z2 = (p.sel(level=200) / G).values; z5 = (p.sel(level=500) / G).values
            lm = (lons_d >= VON_W) & (lons_d <= VON_E)
            ov = (z2[:, lm] >= SAH_TH) & (z5[:, lm] >= WNP_TH)
            von_val = np.nan
            if ov.any():
                ra = ov.any(axis=1); ni = np.where(ra)[0]
                if len(ni) > 0: von_val = lats_d[ni[0]]
            yr_von.append(von_val)
            ps += pd.Timedelta(days=5)
        von_north.append(np.nanmean(yr_von) if any(np.isfinite(x) for x in yr_von) else np.nan)
    von_north = np.array(von_north)

    # ---- Lead-lag correlation ----
    print("4. Lead-lag...", flush=True)
    von_dt = detrend(years, von_north)
    months_test = list(range(4, 10))
    mon_names = {4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep"}
    r_vals, p_vals = [], []
    for mon in months_test:
        arr_dt = detrend(years, eof2_monthly[mon])
        m = np.isfinite(arr_dt) & np.isfinite(von_dt)
        r, p = stats.pearsonr(arr_dt[m], von_dt[m])
        r_vals.append(r)
        p_vals.append(p)

    # Partial correlations
    jun_dt = detrend(years, eof2_monthly[6])
    pc2_ja_dt = detrend(years, pc2_ja)
    m3 = np.isfinite(jun_dt) & np.isfinite(von_dt) & np.isfinite(pc2_ja_dt)

    X = np.column_stack([np.ones(m3.sum()), pc2_ja_dt[m3]])
    res_von = von_dt[m3] - X @ np.linalg.lstsq(X, von_dt[m3], rcond=None)[0]
    res_jun = jun_dt[m3] - X @ np.linalg.lstsq(X, jun_dt[m3], rcond=None)[0]
    r_part_jun, p_part_jun = stats.pearsonr(res_jun, res_von)

    X2 = np.column_stack([np.ones(m3.sum()), jun_dt[m3]])
    res_von2 = von_dt[m3] - X2 @ np.linalg.lstsq(X2, von_dt[m3], rcond=None)[0]
    res_ja = pc2_ja_dt[m3] - X2 @ np.linalg.lstsq(X2, pc2_ja_dt[m3], rcond=None)[0]
    r_part_ja, p_part_ja = stats.pearsonr(res_ja, res_von2)

    # ---- PLOT ----
    print("5. Plotting...", flush=True)
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.92, bottom=0.12, wspace=0.30)

    # (a) Lead-lag bar chart
    ax = axes[0]
    colors = ["#1565C0" if mon <= 6 else "#C62828" if mon <= 8 else "#888888"
              for mon in months_test]
    bars = ax.bar([mon_names[m] for m in months_test], r_vals, color=colors, alpha=0.8,
                  edgecolor="k", linewidth=0.5)
    for i, (r, p) in enumerate(zip(r_vals, p_vals)):
        star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        ax.text(i, r + 0.02 * np.sign(r), f"{r:.2f}{star}",
                ha="center", va="bottom" if r >= 0 else "top", fontsize=13,
                fontweight="bold" if p < 0.05 else "normal")
    ax.axhline(0, color="k", lw=0.8)
    ax.axhspan(-0.30, 0.30, alpha=0.05, color="gray")
    ax.axvline(2.5, color="#E67E22", lw=2, ls="--", alpha=0.6)
    ax.text(1.0, 0.55, "PRE-season", fontsize=13, ha="center", color="#1565C0",
            fontweight="bold")
    ax.text(4.0, 0.55, "CONCURRENT", fontsize=13, ha="center", color="#C62828",
            fontweight="bold")
    ax.set_ylabel("Detrended r (monthly EOF2 vs JA VON north)")
    ax.set_title("(a) Monthly EOF2 projection vs VON extent", loc="left",
                 fontweight="bold", pad=5)
    ax.set_ylim(-0.2, 0.65)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # (b) Scatter: Jun EOF2 vs VON north
    ax = axes[1]
    m = np.isfinite(jun_dt) & np.isfinite(von_dt)
    r_jun, p_jun = stats.pearsonr(jun_dt[m], von_dt[m])
    sc = ax.scatter(jun_dt[m], von_dt[m], c=years[m], cmap="RdYlBu_r",
                    s=42, edgecolors="white", linewidth=0.5, zorder=3,
                    vmin=YEAR0, vmax=YEAR1)
    sl, ic, *_ = stats.linregress(jun_dt[m], von_dt[m])
    xl = np.linspace(jun_dt[m].min(), jun_dt[m].max(), 50)
    ax.plot(xl, sl * xl + ic, color="#1565C0", lw=2, zorder=2)
    ax.axhline(0, color="#bbb", lw=0.6); ax.axvline(0, color="#bbb", lw=0.6)
    ax.text(0.05, 0.95, f"r = {r_jun:+.3f}\np = {p_jun:.4f}",
            transform=ax.transAxes, fontsize=14, va="top", fontweight="bold",
            color="#1565C0", bbox=dict(facecolor="white", edgecolor="none",
                                       alpha=0.7, boxstyle="round,pad=0.18"))
    ax.set_xlabel("June EOF2 projection (detrended)")
    ax.set_ylabel("JA VON north (detrended)")
    ax.set_title("(b) Pre-season (Jun) EOF2 vs VON", loc="left",
                 fontweight="bold", pad=5)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)
    cb = plt.colorbar(sc, ax=ax, orientation="vertical", pad=0.02, shrink=0.82)
    cb.set_label("Year", fontsize=12); cb.ax.tick_params(labelsize=11)

    # (c) Partial correlation summary
    ax = axes[2]
    labels_pc = ["Jun EOF2\n→ VON\n| JA EOF2", "JA EOF2\n→ VON\n| Jun EOF2"]
    vals_pc = [r_part_jun, r_part_ja]
    pvals_pc = [p_part_jun, p_part_ja]
    cols_pc = ["#1565C0", "#C62828"]

    bars2 = ax.bar(labels_pc, vals_pc, color=cols_pc, alpha=0.8,
                   edgecolor="k", linewidth=0.5, width=0.5)
    for i, (r, p) in enumerate(zip(vals_pc, pvals_pc)):
        star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        ax.text(i, r + 0.02, f"r={r:.2f}{star}\np={p:.3f}",
                ha="center", va="bottom", fontsize=14, fontweight="bold")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("Partial correlation")
    ax.set_title("(c) Partial correlations", loc="left",
                 fontweight="bold", pad=5)
    ax.set_ylim(-0.1, 0.65)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    for ext in ["png", "pdf"]:
        p = f"{QUALITY_OUT}/Fig_EOF2_VON_causal_test.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
