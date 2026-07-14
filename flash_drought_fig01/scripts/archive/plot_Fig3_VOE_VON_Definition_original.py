#!/usr/bin/env python3
"""Diagnose SAH/WNPSH configuration that separates VOE from VON.
Key: WNPSH northward extent vs westward extent.
ORIGINAL VERSION (restored).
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
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15,
                     "xtick.labelsize": 14, "ytick.labelsize": 14})

G = 9.80665; YEAR0 = 1982; YEAR1 = 2024
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
OUTD = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
QUALITY_OUT = OUTD + "/FINAL_QUALITY"
SAH_TH = 12520; WNP_TH = 5880; VON_W = 115; VON_E = 145
years = np.arange(YEAR0, YEAR1 + 1)


def roll_lon(da):
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da.sel(longitude=slice(-80, 180))


def find_bnd(z, th, lats, lons, ls, ln, side, lon_lo, lon_hi):
    lm = (lats <= ln) & (lats >= ls)
    om = (lons >= lon_lo) & (lons <= lon_hi)
    r = z[np.ix_(lm, om)]; mk = r >= th
    ll = lons[om]
    if not mk.any(): return np.nan
    bs = []
    for ri in range(mk.shape[0]):
        row = mk[ri]
        if row.any():
            if side == "east": bs.append(ll[np.where(row)[0][-1]])
            else: bs.append(ll[np.where(row)[0][0]])
    return np.mean(bs) if bs else np.nan


def find_north_bnd(z, th, lats, lons, lon_lo, lon_hi):
    lm = (lons >= lon_lo) & (lons <= lon_hi)
    sub = z[:, lm]
    mk = sub >= th
    if not mk.any(): return np.nan
    row_any = mk.any(axis=1)
    idx = np.where(row_any)[0]
    if len(idx) == 0: return np.nan
    return lats[idx[0]]


def main():
    print("Computing pentad SAH/WNPSH diagnostics...", flush=True)

    all_data = []
    for year in years:
        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        data = roll_lon(ds["z"].sel(level=[200, 500], latitude=slice(80, 5),
                                     time=slice(f"{year}-07-01", f"{year}-08-31")).load())
        ds.close()
        ld = data.latitude.values; lo = data.longitude.values
        td = pd.to_datetime(data.time.values)
        ps = pd.Timestamp(f"{year}-07-01")
        while ps <= pd.Timestamp(f"{year}-08-26"):
            pe = ps + pd.Timedelta(days=4)
            m = (td >= ps) & (td <= pe)
            if m.sum() == 0: ps += pd.Timedelta(days=5); continue
            p = data.isel(time=m).mean("time")
            z2 = (p.sel(level=200) / G).values
            z5 = (p.sel(level=500) / G).values

            sah_east = find_bnd(z2, SAH_TH, ld, lo, 30, 40, "east", 40, 160)
            wnpsh_west = find_bnd(z5, WNP_TH, ld, lo, 20, 35, "west", 90, 160)
            wnpsh_north = find_north_bnd(z5, WNP_TH, ld, lo, 110, 160)
            sah_north_local = find_north_bnd(z2, SAH_TH, ld, lo, 115, 145)
            wnp_north_local = find_north_bnd(z5, WNP_TH, ld, lo, 115, 145)

            lm2 = (lo >= VON_W) & (lo <= VON_E)
            ov = (z2[:, lm2] >= SAH_TH) & (z5[:, lm2] >= WNP_TH)
            von_val = np.nan
            if ov.any():
                ra = ov.any(axis=1); ni = np.where(ra)[0]
                if len(ni) > 0: von_val = ld[ni[0]]

            se30 = find_bnd(z2, SAH_TH, ld, lo, 30, 40, "east", 40, 160)
            ww30 = find_bnd(z5, WNP_TH, ld, lo, 30, 40, "west", 90, 160)
            voe_val = se30 - ww30 if np.isfinite(se30) and np.isfinite(ww30) else np.nan

            all_data.append({
                "date": ps, "year": year,
                "sah_east": sah_east,
                "wnpsh_west": wnpsh_west,
                "wnpsh_north": wnpsh_north,
                "sah_north_local": sah_north_local,
                "wnp_north_local": wnp_north_local,
                "von_north": von_val,
                "voe": voe_val,
            })
            ps += pd.Timedelta(days=5)

    df = pd.DataFrame(all_data)
    print(f"Total pentads: {len(df)}")

    sah_east_clim = df["sah_east"].mean()
    wnpsh_west_clim = df["wnpsh_west"].mean()
    wnpsh_north_clim = df["wnpsh_north"].mean()

    df["sah_east_anom"] = df["sah_east"] - sah_east_clim
    df["wnpsh_west_anom"] = df["wnpsh_west"] - wnpsh_west_clim
    df["wnpsh_north_anom"] = df["wnpsh_north"] - wnpsh_north_clim

    voe_q67 = df["voe"].quantile(0.67)
    von_high = df["von_north"] >= 33
    voe_high = df["voe"] >= voe_q67

    df["cat"] = "Neither"
    df.loc[von_high & ~voe_high, "cat"] = "VON-only"
    df.loc[voe_high & ~von_high, "cat"] = "VOE-only"
    df.loc[von_high & voe_high, "cat"] = "Both"

    print("\nPlotting...", flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.subplots_adjust(left=0.08, right=0.96, top=0.96, bottom=0.08,
                        hspace=0.30, wspace=0.28)

    cat_colors = {"VON-only": "#1B5E20", "VOE-only": C_SE,
                  "Both": "#E65100", "Neither": "#BDBDBD"}
    cat_markers = {"VON-only": "^", "VOE-only": "s", "Both": "D", "Neither": "."}

    ax = axes[0, 0]
    for cat in ["Neither", "Both", "VOE-only", "VON-only"]:
        sub = df[df["cat"] == cat]
        ax.scatter(sub["sah_east_anom"], sub["wnpsh_north_anom"],
                   c=cat_colors[cat], marker=cat_markers[cat],
                   s=20 if cat == "Neither" else 40, alpha=0.5 if cat == "Neither" else 0.8,
                   label=f"{cat} (n={len(sub)})", zorder=2 if cat == "Neither" else 4)
    ax.axhline(0, color="#999", lw=0.6); ax.axvline(0, color="#999", lw=0.6)
    ax.set_xlabel("SAH east anomaly (deg lon)")
    ax.set_ylabel("WNPSH north anomaly (deg lat)")
    ax.set_title("(a) SAH east ext. vs WNPSH northward", loc="left", fontweight="bold", pad=5)
    ax.legend(frameon=False, fontsize=11, loc="upper left", markerscale=1.5)
    ax.grid(axis="both", color="#D0D0D0", lw=0.35, alpha=0.5)
    despine(ax)

    ax = axes[0, 1]
    for cat in ["Neither", "Both", "VOE-only", "VON-only"]:
        sub = df[df["cat"] == cat]
        ax.scatter(sub["sah_east_anom"], -sub["wnpsh_west_anom"],
                   c=cat_colors[cat], marker=cat_markers[cat],
                   s=20 if cat == "Neither" else 40, alpha=0.5 if cat == "Neither" else 0.8,
                   label=f"{cat} (n={len(sub)})", zorder=2 if cat == "Neither" else 4)
    ax.axhline(0, color="#999", lw=0.6); ax.axvline(0, color="#999", lw=0.6)
    ax.set_xlabel("SAH east anomaly (deg lon)")
    ax.set_ylabel("WNPSH westward anomaly (deg lon)")
    ax.set_title("(b) SAH east ext. vs WNPSH westward", loc="left", fontweight="bold", pad=5)
    ax.legend(frameon=False, fontsize=11, loc="upper left", markerscale=1.5)
    ax.grid(axis="both", color="#D0D0D0", lw=0.35, alpha=0.5)
    despine(ax)

    ax = axes[1, 0]
    for cat in ["Neither", "Both", "VOE-only", "VON-only"]:
        sub = df[df["cat"] == cat]
        ax.scatter(-sub["wnpsh_west_anom"], sub["wnpsh_north_anom"],
                   c=cat_colors[cat], marker=cat_markers[cat],
                   s=20 if cat == "Neither" else 40, alpha=0.5 if cat == "Neither" else 0.8,
                   label=f"{cat} (n={len(sub)})", zorder=2 if cat == "Neither" else 4)
    ax.axhline(0, color="#999", lw=0.6); ax.axvline(0, color="#999", lw=0.6)
    ax.text(0.95, 0.95, "VON-only\nWNPSH north\n+ west weak", transform=ax.transAxes,
            fontsize=11, ha="right", va="top", color="#1B5E20", fontweight="bold")
    ax.text(0.05, 0.05, "VOE-only\nWNPSH west\n+ north weak", transform=ax.transAxes,
            fontsize=11, ha="left", va="bottom", color=C_SE, fontweight="bold")
    ax.set_xlabel("WNPSH westward anomaly (deg lon)")
    ax.set_ylabel("WNPSH northward anomaly (deg lat)")
    ax.set_title("(c) WNPSH north vs west — separation axis", loc="left", fontweight="bold", pad=5)
    ax.legend(frameon=False, fontsize=11, loc="upper left", markerscale=1.5)
    ax.grid(axis="both", color="#D0D0D0", lw=0.35, alpha=0.5)
    despine(ax)

    ax = axes[1, 1]
    cats_plot = ["VON-only", "VOE-only", "Both"]
    x = np.arange(3)
    w = 0.25
    for i, (col, label, color) in enumerate([
        ("sah_east_anom", "SAH east", "#1A237E"),
        ("wnpsh_north_anom", "WNPSH north", "#1B5E20"),
        ("wnpsh_west_anom", "WNPSH west", C_SE),
    ]):
        vals = [df[df["cat"] == c][col].mean() for c in cats_plot]
        if col == "wnpsh_west_anom":
            vals = [-v for v in vals]
            label = "WNPSH westward"
        ax.bar(x + (i - 1) * w, vals, w, label=label, color=color, alpha=0.8,
               edgecolor="k", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(cats_plot)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("Anomaly (deg)")
    ax.set_title("(d) Mean SAH/WNPSH anomaly by category", loc="left", fontweight="bold", pad=5)
    ax.legend(frameon=False, fontsize=12, loc="upper right")
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    for ext in ["png", "pdf"]:
        p = f"{QUALITY_OUT}/Fig3_VOE_VON_Definition_original.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
