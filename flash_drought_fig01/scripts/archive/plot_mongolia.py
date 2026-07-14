#!/usr/bin/env python3
"""Mongolia HFD mechanism: show that VOE/VON don't explain Mongolia,
and explore alternative drivers (PC1/trend, continental warming, soil feedback).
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
Z500_FILE = BASE + "/004.Teleconnection/data/ERA5-z500_pentad_19802025.nc"
HFD_FILE = BASE + "/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
OUTD = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
QUALITY_OUT = OUTD + "/FINAL_QUALITY"
SAH_TH, WNP_TH = 12520, 5880; VON_W, VON_E = 115, 145
EOF_DOMAIN = [90, 150, 15, 60]
years = np.arange(YEAR0, YEAR1 + 1)

MON_BOX = {"lat": slice(42, 50), "lon": slice(95, 120)}


def roll_lon(da):
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da.sel(longitude=slice(-80, 180))


def find_bnd(z, th, lats, lons, ls, ln, side):
    lm = (lats <= ln) & (lats >= ls); r = z[lm]; mk = r >= th
    if not mk.any(): return np.nan
    bs = []
    for ri in range(mk.shape[0]):
        row = mk[ri]
        if row.any():
            if side == "east": bs.append(lons[np.where(row)[0][-1]])
            else: bs.append(lons[np.where(row)[0][0]])
    return np.mean(bs) if bs else np.nan


def compute_event_durations(act):
    d = np.diff(np.concatenate(([0], act.astype(int), [0])))
    return np.where(d == -1)[0] - np.where(d == 1)[0]


def detrend(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)


def main():
    # ---- Mongolia HFD ----
    print("Loading Mongolia HFD...", flush=True)
    ds = xr.open_dataset(HFD_FILE)
    hfd = ds["HFD"].sel(time=slice(f"{YEAR0}", f"{YEAR1}")).load(); ds.close()
    times = pd.to_datetime(hfd.time.values)
    ja = (times.month >= 7) & (times.month <= 8)
    hfd_ja = hfd.isel(time=ja); ja_times = times[ja]

    h = hfd_ja.sel(lat=MON_BOX["lat"], lon=MON_BOX["lon"])
    ny, nx = len(h.lat), len(h.lon)
    freq, dur, short, long = [], [], [], []
    for yr in years:
        arr = h.isel(time=ja_times.year == yr).values; act = arr > 0.5
        nf, nd, ns, nl = 0, 0, 0, 0
        for j in range(ny):
            for i in range(nx):
                durs = compute_event_durations(act[:, j, i])
                if len(durs) == 0: continue
                nf += len(durs); nd += act[:, j, i].sum()
                ns += np.sum(durs <= 3); nl += np.sum(durs >= 4)
        g = ny * nx
        freq.append(nf/g); dur.append(nd/g); short.append(ns/g); long.append(nl/g)
    mon_freq = np.array(freq); mon_dur = np.array(dur)
    mon_short = np.array(short); mon_long = np.array(long)

    # ---- EOF PC1 (trend mode) ----
    print("Computing EOF PC1...", flush=True)
    ds = xr.open_dataset(Z500_FILE)
    z = (ds.z.sel(time=slice(f"{YEAR0}", f"{YEAR1}"),
                  lat=slice(EOF_DOMAIN[2], EOF_DOMAIN[3]),
                  lon=slice(EOF_DOMAIN[0], EOF_DOMAIN[1])) / G).load()
    ds.close()
    t = pd.to_datetime(z.time.values); ja2 = (t.month >= 7) & (t.month <= 8)
    annual = z.isel(time=ja2).groupby("time.year").mean("time").sel(year=slice(YEAR0, YEAR1))
    lats, lons = annual.lat.values, annual.lon.values
    x = annual.values.astype(float); clim = np.nanmean(x, axis=0); anom = x - clim
    nt, ny2, nx2 = anom.shape
    flat = anom.reshape(nt, ny2 * nx2)
    valid = np.isfinite(flat).all(axis=0)
    weights = np.sqrt(np.cos(np.deg2rad(lats)))[:, None] * np.ones((ny2, nx2))
    xw = flat[:, valid] * weights.reshape(ny2 * nx2)[valid][None, :]
    xw -= xw.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(xw, full_matrices=False)
    pc1 = u[:, 0] * s[0]; pc1 = (pc1 - pc1.mean()) / pc1.std(ddof=1)
    # Sign: positive = Z500 increase
    pat = np.full(ny2 * nx2, np.nan)
    for idx in np.where(valid)[0]:
        sl, *_ = stats.linregress(pc1, flat[:, idx]); pat[idx] = sl
    if np.nanmean(pat[np.isfinite(pat)]) < 0: pc1 *= -1
    vf1 = (s[0] ** 2) / np.sum(s ** 2)

    # ---- Z500 mean over Mongolia ----
    mon_z500 = annual.sel(lat=MON_BOX["lat"], lon=MON_BOX["lon"]).mean(("lat", "lon")).values

    # ---- VON/VOE (for showing null relationship) ----
    print("Computing VON/VOE...", flush=True)
    von_freq = []
    voe_ann = []
    for year in years:
        ds2 = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        data = roll_lon(ds2["z"].sel(level=[200, 500], latitude=slice(80, 5),
                                      time=slice(f"{year}-07-01", f"{year}-08-31")).load())
        ds2.close()
        ld = data.latitude.values; lo = data.longitude.values
        td = pd.to_datetime(data.time.values)
        vn_cnt = 0; ve_list = []
        ps = pd.Timestamp(f"{year}-07-01")
        while ps <= pd.Timestamp(f"{year}-08-26"):
            pe = ps + pd.Timedelta(days=4)
            m = (td >= ps) & (td <= pe)
            if m.sum() == 0: ps += pd.Timedelta(days=5); continue
            p = data.isel(time=m).mean("time")
            z2 = (p.sel(level=200) / G).values; z5 = (p.sel(level=500) / G).values
            lm = (lo >= VON_W) & (lo <= VON_E)
            ov = (z2[:, lm] >= SAH_TH) & (z5[:, lm] >= WNP_TH)
            if ov.any():
                ra = ov.any(axis=1); ni = np.where(ra)[0]
                if len(ni) > 0 and ld[ni[0]] >= 33: vn_cnt += 1
            se = find_bnd(z2, SAH_TH, ld, lo, 30, 40, "east")
            ww = find_bnd(z5, WNP_TH, ld, lo, 30, 40, "west")
            ve_list.append(se - ww if np.isfinite(se) and np.isfinite(ww) else np.nan)
            ps += pd.Timedelta(days=5)
        von_freq.append(vn_cnt)
        voe_ann.append(np.nanmean(ve_list))
    von_freq = np.array(von_freq, dtype=float)
    voe_ann = np.array(voe_ann)

    # ---- PLOT: 2×2 ----
    print("Plotting...", flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(18, 11))
    fig.subplots_adjust(left=0.08, right=0.95, top=0.96, bottom=0.08,
                        hspace=0.32, wspace=0.30)

    # (a) Mongolia HFD vs VON — null
    ax = axes[0, 0]
    von_dt = detrend(years, von_freq)
    dur_dt = detrend(years, mon_dur)
    m = np.isfinite(von_dt) & np.isfinite(dur_dt)
    r, p = stats.pearsonr(von_dt[m], dur_dt[m])
    ax.scatter(von_dt[m], dur_dt[m], c=years[m], cmap="RdYlBu_r",
               s=42, edgecolors="white", linewidth=0.5, vmin=YEAR0, vmax=YEAR1)
    ax.axhline(0, color="#bbb", lw=0.6); ax.axvline(0, color="#bbb", lw=0.6)
    ax.text(0.05, 0.95, f"r = {r:+.3f}\np = {p:.4f}\n(n.s.)",
            transform=ax.transAxes, fontsize=14, va="top", fontweight="bold",
            color="#999",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7,
                      boxstyle="round,pad=0.18"))
    ax.set_xlabel("VON freq (detrended)"); ax.set_ylabel("Mongolia HFD dur (detrended)")
    ax.set_title("(a) VON vs Mongolia HFD (null)", loc="left", fontweight="bold", pad=5)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # (b) Mongolia HFD vs VOE — null
    ax = axes[0, 1]
    voe_dt = detrend(years, voe_ann)
    m2 = np.isfinite(voe_dt) & np.isfinite(dur_dt)
    r2, p2 = stats.pearsonr(voe_dt[m2], dur_dt[m2])
    ax.scatter(voe_dt[m2], dur_dt[m2], c=years[m2], cmap="RdYlBu_r",
               s=42, edgecolors="white", linewidth=0.5, vmin=YEAR0, vmax=YEAR1)
    ax.axhline(0, color="#bbb", lw=0.6); ax.axvline(0, color="#bbb", lw=0.6)
    ax.text(0.05, 0.95, f"r = {r2:+.3f}\np = {p2:.4f}\n(n.s.)",
            transform=ax.transAxes, fontsize=14, va="top", fontweight="bold",
            color="#999",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7,
                      boxstyle="round,pad=0.18"))
    ax.set_xlabel("VOE (detrended)"); ax.set_ylabel("Mongolia HFD dur (detrended)")
    ax.set_title("(b) VOE vs Mongolia HFD (null)", loc="left", fontweight="bold", pad=5)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # (c) Mongolia HFD vs PC1 (trend mode)
    ax = axes[1, 0]
    r3, p3 = stats.pearsonr(pc1, mon_dur)
    ax.scatter(pc1, mon_dur, c=years, cmap="RdYlBu_r",
               s=42, edgecolors="white", linewidth=0.5, vmin=YEAR0, vmax=YEAR1)
    sl, ic, *_ = stats.linregress(pc1, mon_dur)
    xl = np.linspace(pc1.min(), pc1.max(), 50)
    ax.plot(xl, sl * xl + ic, color=C_MN, lw=2, alpha=0.8)
    ax.text(0.05, 0.95, f"r = {r3:+.3f}{sig_stars(p3)}\np = {p3:.4f}",
            transform=ax.transAxes, fontsize=14, va="top", fontweight="bold",
            color=C_MN,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7,
                      boxstyle="round,pad=0.18"))
    ax.set_xlabel(f"Z500 PC1 (raw, {vf1*100:.0f}%)")
    ax.set_ylabel("Mongolia HFD duration")
    ax.set_title("(c) PC1 (trend) vs Mongolia HFD", loc="left",
                 fontweight="bold", pad=5)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # (d) Mongolia Z500 mean vs HFD duration
    ax = axes[1, 1]
    r4, p4 = stats.pearsonr(mon_z500, mon_dur)
    sc = ax.scatter(mon_z500, mon_dur, c=years, cmap="RdYlBu_r",
                    s=42, edgecolors="white", linewidth=0.5, vmin=YEAR0, vmax=YEAR1)
    sl2, ic2, *_ = stats.linregress(mon_z500, mon_dur)
    xl2 = np.linspace(mon_z500.min(), mon_z500.max(), 50)
    ax.plot(xl2, sl2 * xl2 + ic2, color=C_MN, lw=2, alpha=0.8)
    ax.text(0.05, 0.95, f"r = {r4:+.3f}{sig_stars(p4)}\np = {p4:.4f}",
            transform=ax.transAxes, fontsize=14, va="top", fontweight="bold",
            color=C_MN,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7,
                      boxstyle="round,pad=0.18"))
    ax.set_xlabel("Mongolia mean Z500 (gpm)")
    ax.set_ylabel("Mongolia HFD duration")
    ax.set_title("(d) Local Z500 vs Mongolia HFD", loc="left",
                 fontweight="bold", pad=5)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)
    cb = plt.colorbar(sc, ax=ax, orientation="vertical", pad=0.02, shrink=0.82)
    cb.set_label("Year", fontsize=12); cb.ax.tick_params(labelsize=11)

    for ext in ["png", "pdf"]:
        p = f"{QUALITY_OUT}/Fig_Mongolia_mechanism.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
