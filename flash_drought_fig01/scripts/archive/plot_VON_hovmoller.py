#!/usr/bin/env python3
"""Hovmöller diagram: longitude vs lag-time around VON onset.
Shows wave propagation direction clearly.
(a) Z200 anomaly at 50-65N (extratropical wave train)
(b) Z200 anomaly at 25-40N (subtropical / Silk Road)
(c) Z500 anomaly at 50-65N
(d) Z500 anomaly at 25-40N
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np, pandas as pd, xarray as xr
from scipy import stats, ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fig_style_refined import apply_style, CMAP_DIV, despine
import warnings; warnings.filterwarnings("ignore")

apply_style()
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13})

G = 9.80665
YEAR0, YEAR1 = 1982, 2024
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
OUTD = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
QUALITY_OUT = OUTD + "/FINAL_QUALITY"
SAH_TH, WNP_TH = 12520, 5880
VON_W, VON_E = 115, 145

LAT_BANDS = [(50, 70, "50\u201370\u00b0N (high-lat)"),
             (30, 45, "30\u201345\u00b0N (midlat)"),
             (10, 25, "10\u201325\u00b0N (tropical)")]
DAY_LAGS = np.arange(-40, 11)  # -40d to +10d, daily


def roll_lon(ds_or_da):
    ds_or_da = ds_or_da.assign_coords(
        longitude=((ds_or_da.longitude + 180) % 360) - 180
    ).sortby("longitude")
    return ds_or_da.sel(longitude=slice(-80, 180))


def main():
    years = np.arange(YEAR0, YEAR1 + 1)

    # ---- Step 1: Find VON onset dates ----
    print("Finding VON onset dates...", flush=True)
    onset_dates = []
    for year in years:
        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        zdata = ds["z"].sel(level=[200, 500], latitude=slice(80, 5),
                            time=slice(f"{year}-07-01", f"{year}-08-31")).load()
        zdata = roll_lon(zdata)
        ds.close()
        lats = zdata.latitude.values; lons = zdata.longitude.values
        td = pd.to_datetime(zdata.time.values)
        ps = pd.Timestamp(f"{year}-07-01")
        while ps <= pd.Timestamp(f"{year}-08-26"):
            pe = ps + pd.Timedelta(days=4)
            m = (td >= ps) & (td <= pe)
            if m.sum() == 0:
                ps += pd.Timedelta(days=5); continue
            p = zdata.isel(time=m).mean("time")
            z2 = (p.sel(level=200) / G).values
            z5 = (p.sel(level=500) / G).values
            lm = (lons >= VON_W) & (lons <= VON_E)
            ov = (z2[:, lm] >= SAH_TH) & (z5[:, lm] >= WNP_TH)
            if ov.any():
                ra = ov.any(axis=1); ni = np.where(ra)[0]
                if len(ni) > 0 and lats[ni[0]] >= 33:
                    onset_dates.append(ps)
            ps += pd.Timedelta(days=5)
    print(f"  VON onset dates: {len(onset_dates)}")

    # ---- Step 2: Build DOY climatology ----
    print("Building daily climatology...", flush=True)
    # Get grid
    ds = xr.open_dataset(f"{DAILY}/ERA5davg_{years[0]}.nc")
    tmp = roll_lon(ds["z"].sel(level=200, latitude=slice(80, 5)))
    lats = tmp.latitude.values; lons = tmp.longitude.values
    ny, nx = len(lats), len(lons)
    ds.close()

    doy_sum = {200: np.zeros((366, ny, nx)), 500: np.zeros((366, ny, nx))}
    doy_cnt = np.zeros(366)
    for year in years:
        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        sel = dict(latitude=slice(80, 5),
                   time=slice(f"{year}-05-20", f"{year}-09-30"))
        for lev in [200, 500]:
            zl = roll_lon((ds["z"].sel(level=lev, **sel) / G).load())
            for ti in range(len(zl.time)):
                doy = pd.to_datetime(zl.time.values[ti]).timetuple().tm_yday - 1
                doy_sum[lev][doy] += zl.values[ti]
                if lev == 200:
                    doy_cnt[doy] += 1
        ds.close()
        print(f"  {year}", end=" ", flush=True)
    print()

    doy_clim = {}
    for lev in [200, 500]:
        doy_clim[lev] = np.where(doy_cnt[:, None, None] > 0,
                                  doy_sum[lev] / doy_cnt[:, None, None], np.nan)

    # ---- Step 3: Hovmöller composite ----
    print("Computing Hovmöller composite...", flush=True)
    # For each lat band, compute lon-mean anomaly at each lag
    hov = {}
    for lev in [200, 500]:
        for lat_lo, lat_hi, _ in LAT_BANDS:
            key = (lev, lat_lo, lat_hi)
            lat_mask = (lats >= lat_lo) & (lats <= lat_hi)
            w = np.cos(np.deg2rad(lats[lat_mask]))
            w = w / w.sum()

            hov_data = np.full((len(DAY_LAGS), nx), np.nan)
            for li, lag in enumerate(DAY_LAGS):
                fields = []
                for onset in onset_dates:
                    target = onset + pd.Timedelta(days=int(lag))
                    yr = target.year
                    try:
                        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{yr}.nc")
                        p = roll_lon(ds["z"].sel(level=lev, latitude=slice(80, 5),
                                                  time=str(target.date())).load())
                        ds.close()
                        if "time" in p.dims:
                            p = p.isel(time=0)
                        raw = (p / G).values
                        doy = target.timetuple().tm_yday - 1
                        anom = raw - doy_clim[lev][doy]
                        # Lat-weighted mean over band
                        band = anom[lat_mask]
                        fields.append(np.average(band, axis=0, weights=w))
                    except Exception:
                        continue
                if fields:
                    hov_data[li] = np.nanmean(fields, axis=0)
            hov[key] = hov_data
            print(f"  Done: Z{lev}, {lat_lo}-{lat_hi}N")

    # ---- Plot ----
    print("Plotting...", flush=True)
    fig, axes = plt.subplots(2, 3, figsize=(26, 12))
    fig.subplots_adjust(left=0.06, right=0.96, top=0.94, bottom=0.08,
                        hspace=0.30, wspace=0.28)

    configs = [
        (0, 0, 200, 50, 70, 30, "(a) Z200, 50\u201370\u00b0N"),
        (0, 1, 200, 30, 45, 30, "(b) Z200, 30\u201345\u00b0N"),
        (0, 2, 200, 10, 25, 20, "(c) Z200, 10\u201325\u00b0N"),
        (1, 0, 500, 50, 70, 25, "(d) Z500, 50\u201370\u00b0N"),
        (1, 1, 500, 30, 45, 25, "(e) Z500, 30\u201345\u00b0N"),
        (1, 2, 500, 10, 25, 15, "(f) Z500, 10\u201325\u00b0N"),
    ]

    for ri, ci, lev, lat_lo, lat_hi, vmax, title in configs:
        ax = axes[ri, ci]
        key = (lev, lat_lo, lat_hi)
        data = hov[key]

        # Light smoothing
        data_sm = ndimage.uniform_filter(np.nan_to_num(data), size=(2, 3))

        levels = np.linspace(-vmax, vmax, 17)
        cf = ax.contourf(lons, DAY_LAGS, data_sm, levels=levels, cmap=CMAP_DIV,
                         extend="both")
        ax.contour(lons, DAY_LAGS, data_sm,
                   levels=np.arange(-vmax, vmax + 1, vmax // 2),
                   colors="#333", linewidths=0.5)

        ax.axhline(0, color="k", lw=2, ls="--")
        # Mark Korea-Japan longitude
        ax.axvspan(120, 145, alpha=0.08, color="green", zorder=0)
        ax.text(132, DAY_LAGS[-1] - 2, "KR-JP", fontsize=10, ha="center",
                color="#1B5E20", fontweight="bold")

        ax.set_xlabel("Longitude (\u00b0E)")
        ax.set_ylabel("Lag (days)")
        ax.set_title(title, loc="left", fontweight="bold", pad=5)
        ax.set_xlim(-80, 180)
        ax.set_ylim(DAY_LAGS[0], DAY_LAGS[-1])
        ax.invert_yaxis()

        cb = plt.colorbar(cf, ax=ax, orientation="vertical", pad=0.02, shrink=0.9)
        cb.set_label("gpm", fontsize=12)
        cb.ax.tick_params(labelsize=11)

    for ext in ["png", "pdf"]:
        p = f"{QUALITY_OUT}/Fig_VON_Hovmoller.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
