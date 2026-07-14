#!/usr/bin/env python3
"""VON mechanism: DAILY Z500 composite at 5-day intervals.
Uses daily ERA5 data directly, composited around VON onset dates.
Lags: -30, -25, -20, -15, -10, -5, 0 days.
Domain: Atlantic to Pacific (-60E to 180E).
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
import matplotlib.ticker as mticker
from matplotlib.patches import Rectangle
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter
from fig_style_refined import apply_style, CMAP_DIV, PROJ, despine
import warnings; warnings.filterwarnings("ignore")

apply_style()
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13,
                     "xtick.labelsize": 11, "ytick.labelsize": 11})

G = 9.80665
a_earth = 6.371e6
OMEGA = 7.292e-5
YEAR0, YEAR1 = 1982, 2024
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
OUTD = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
QUALITY_OUT = OUTD + "/FINAL_QUALITY"
SAH_TH, WNP_TH = 12520, 5880
VON_W, VON_E = 115, 145
MAP_DOMAIN = [-60, 180, 5, 80]
DAY_LAGS = [-30, -25, -20, -15, -10, -5, 0]
ALL_LEVELS = [200, 500, 850]

BOXES = {"Korea": ([125, 130], [33, 38], "#0D47A1"),
         "Japan": ([130, 142], [30, 40], "#1B5E20")}


def roll_lon(ds_or_da):
    """Roll longitude from 0-360 to -180..180 and subset to -65..180."""
    ds_or_da = ds_or_da.assign_coords(
        longitude=((ds_or_da.longitude + 180) % 360) - 180
    ).sortby("longitude")
    return ds_or_da.sel(longitude=slice(-65, 180))


def setup_map(ax):
    ax.set_extent(MAP_DOMAIN, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F5F3EE", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white", zorder=0)
    ax.coastlines("50m", linewidth=0.5, color="#333", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.25,
                   edgecolor="#888", zorder=5)
    ax.set_xticks([-40, 0, 40, 80, 120, 160], crs=PROJ)
    ax.set_yticks([20, 40, 60], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(mticker.NullFormatter())
    ax.tick_params(labelsize=10, length=3, width=0.6)


def compute_waf(psi_anom, u_clim, v_clim, lats, lons, p_hPa):
    if lats[0] > lats[-1]:
        psi_anom = psi_anom[::-1]; u_clim = u_clim[::-1]; v_clim = v_clim[::-1]
        lats_a = lats[::-1]; flipped = True
    else:
        lats_a = lats; flipped = False
    ny, nx = psi_anom.shape
    coslat = np.cos(np.deg2rad(lats_a))[:, None] * np.ones((ny, nx))
    coslat = np.maximum(coslat, 0.1)
    dy = np.gradient(np.deg2rad(lats_a)) * a_earth
    dx = np.gradient(np.deg2rad(lons)) * a_earth * coslat
    dpx = np.gradient(psi_anom, axis=1) / dx
    dpy = np.gradient(psi_anom, axis=0) / dy[:, None]
    d2px2 = np.gradient(dpx, axis=1) / dx
    d2py2 = np.gradient(dpy, axis=0) / dy[:, None]
    d2pxy = np.gradient(dpx, axis=0) / dy[:, None]
    spd = np.sqrt(u_clim**2 + v_clim**2) + 1e-10
    pc = (p_hPa / 1000.0) * coslat / (2.0 * spd)
    Fx = pc * (u_clim * (dpx**2 - psi_anom * d2px2) + v_clim * (dpx * dpy - psi_anom * d2pxy))
    Fy = pc * (u_clim * (dpx * dpy - psi_anom * d2pxy) + v_clim * (dpy**2 - psi_anom * d2py2))
    if flipped: Fx = Fx[::-1]; Fy = Fy[::-1]
    Fx = np.where(np.isfinite(Fx), Fx, 0)
    Fy = np.where(np.isfinite(Fy), Fy, 0)
    mag = np.sqrt(Fx**2 + Fy**2)
    vm = mag[mag > 0]
    if len(vm) > 0:
        cap = np.nanpercentile(vm, 99)
        Fx = np.where(mag > cap, Fx * cap / mag, Fx)
        Fy = np.where(mag > cap, Fy * cap / mag, Fy)
    return Fx, Fy


def z_to_psi(z_anom, lats):
    f = 2 * OMEGA * np.sin(np.deg2rad(lats))[:, None]
    f = np.where(np.abs(f) < 1e-6, np.sign(f) * 1e-6, f)
    psi = G * z_anom / f
    return np.where(np.isfinite(psi), psi, 0)


def main():
    years = np.arange(YEAR0, YEAR1 + 1)

    # ---- Step 1: Find VON-only onset dates (pentad level) ----
    print("Step 1: Finding VON-only onset dates...", flush=True)
    onset_dates = []
    for year in years:
        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        zdata = ds["z"].sel(level=[200, 500], latitude=slice(80, 5),
                            time=slice(f"{year}-06-01", f"{year}-09-30")).load()
        ds.close()
        zdata = roll_lon(zdata)
        lats = zdata.latitude.values; lons = zdata.longitude.values
        td = pd.to_datetime(zdata.time.values)

        # Pentad loop
        ps = pd.Timestamp(f"{year}-07-01")  # JA only
        while ps <= pd.Timestamp(f"{year}-08-26"):
            pe = ps + pd.Timedelta(days=4)
            m = (td >= ps) & (td <= pe)
            if m.sum() == 0:
                ps += pd.Timedelta(days=5); continue
            p = zdata.isel(time=m).mean("time")
            z2 = (p.sel(level=200) / G).values
            z5 = (p.sel(level=500) / G).values

            # VON check
            lm = (lons >= VON_W) & (lons <= VON_E)
            ov = (z2[:, lm] >= SAH_TH) & (z5[:, lm] >= WNP_TH)
            von_val = np.nan
            if ov.any():
                ra = ov.any(axis=1); ni = np.where(ra)[0]
                if len(ni) > 0: von_val = lats[ni[0]]

            # VOE check
            lat_mask = (lats <= 40) & (lats >= 30)
            def fb(z, th, s):
                r = z[lat_mask]; mk = r >= th
                if not mk.any(): return np.nan
                bs = []
                for ri in range(mk.shape[0]):
                    row = mk[ri]
                    if row.any():
                        if s == "east": bs.append(lons[np.where(row)[0][-1]])
                        else: bs.append(lons[np.where(row)[0][0]])
                return np.mean(bs) if bs else np.nan
            se = fb(z2, SAH_TH, "east"); ww = fb(z5, WNP_TH, "west")
            voe_val = se - ww if np.isfinite(se) and np.isfinite(ww) else np.nan

            if von_val >= 33:
                onset_dates.append(ps)

            ps += pd.Timedelta(days=5)

    print(f"  VON-only onset dates: {len(onset_dates)}")

    # ---- Step 2: Daily composite ----
    print("Step 2: Computing daily composites...", flush=True)

    # First pass: get grid info
    ds_test = xr.open_dataset(f"{DAILY}/ERA5davg_{years[0]}.nc")
    test = roll_lon(ds_test["z"].sel(level=500, latitude=slice(80, 5)))
    lats = test.latitude.values; lons = test.longitude.values
    ny, nx = len(lats), len(lons)
    ds_test.close()

    # Build DOY climatology for Z200/Z500/Z850 + U/V per level
    print("  Building daily climatology (3 levels)...", flush=True)
    doy_sum_z = {lev: np.zeros((366, ny, nx)) for lev in ALL_LEVELS}
    doy_sum_u = {lev: np.zeros((366, ny, nx)) for lev in ALL_LEVELS}
    doy_sum_v = {lev: np.zeros((366, ny, nx)) for lev in ALL_LEVELS}
    doy_cnt = np.zeros(366)

    for year in years:
        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        sel = dict(latitude=slice(80, 5),
                   time=slice(f"{year}-05-15", f"{year}-09-30"))
        for lev in ALL_LEVELS:
            zl = roll_lon((ds["z"].sel(level=lev, **sel) / G).load())
            ul = roll_lon(ds["u"].sel(level=lev, **sel).load())
            vl = roll_lon(ds["v"].sel(level=lev, **sel).load())
            for ti in range(len(zl.time)):
                doy = pd.to_datetime(zl.time.values[ti]).timetuple().tm_yday - 1
                doy_sum_z[lev][doy] += zl.values[ti]
                doy_sum_u[lev][doy] += ul.values[ti]
                doy_sum_v[lev][doy] += vl.values[ti]
                if lev == ALL_LEVELS[0]:
                    doy_cnt[doy] += 1
        ds.close()
        print(f"    {year}", end=" ", flush=True)
    print()

    doy_clim_z, u_clim_ja, v_clim_ja = {}, {}, {}
    ja_doys = list(range(181, 243))
    for lev in ALL_LEVELS:
        doy_clim_z[lev] = np.where(doy_cnt[:, None, None] > 0,
                                    doy_sum_z[lev] / doy_cnt[:, None, None], np.nan)
        doy_u = np.where(doy_cnt[:, None, None] > 0,
                          doy_sum_u[lev] / doy_cnt[:, None, None], np.nan)
        doy_v = np.where(doy_cnt[:, None, None] > 0,
                          doy_sum_v[lev] / doy_cnt[:, None, None], np.nan)
        u_clim_ja[lev] = np.nanmean(doy_u[ja_doys], axis=0)
        v_clim_ja[lev] = np.nanmean(doy_v[ja_doys], axis=0)

    # Composite daily anomaly at each lag, all 3 levels
    print("  Compositing (3 levels)...", flush=True)
    comp_anom = {lev: {} for lev in ALL_LEVELS}
    comp_raw = {lev: {} for lev in ALL_LEVELS}
    nev = {}

    for lag in DAY_LAGS:
        fields = {lev: {"anom": [], "raw": []} for lev in ALL_LEVELS}
        for onset in onset_dates:
            target = onset + pd.Timedelta(days=lag)
            yr = target.year
            try:
                ds = xr.open_dataset(f"{DAILY}/ERA5davg_{yr}.nc")
                p = roll_lon(ds["z"].sel(level=ALL_LEVELS, latitude=slice(80, 5),
                                         time=str(target.date())).load())
                ds.close()
                if "time" in p.dims:
                    p = p.isel(time=0)
                doy = target.timetuple().tm_yday - 1
                for lev in ALL_LEVELS:
                    raw = (p.sel(level=lev) / G).values
                    fields[lev]["raw"].append(raw)
                    fields[lev]["anom"].append(raw - doy_clim_z[lev][doy])
            except Exception:
                continue

        if fields[ALL_LEVELS[0]]["anom"]:
            nev[lag] = len(fields[ALL_LEVELS[0]]["anom"])
            for lev in ALL_LEVELS:
                comp_anom[lev][lag] = np.nanmean(fields[lev]["anom"], axis=0)
                comp_raw[lev][lag] = np.nanmean(fields[lev]["raw"], axis=0)
            print(f"    lag={lag:+3d}d: n={nev[lag]}")

    # ---- Plot: 3 rows (Z200, Z500, Z850) x 7 lags ----
    print("Plotting...", flush=True)
    n_lags = len(DAY_LAGS)
    fig, axes = plt.subplots(3, n_lags, figsize=(38, 13),
                              subplot_kw={"projection": PROJ})
    fig.subplots_adjust(left=0.025, right=0.99, top=0.96, bottom=0.05,
                        wspace=0.03, hspace=0.18)

    level_cfg = [
        (200, 30, "Z200+WAF", 25),
        (500, 25, "Z500+WAF", 10),
        (850, 15, "Z850+WAF", 15),
    ]
    skip = 4

    for ri, (lev, vmax, row_label, waf_scale) in enumerate(level_cfg):
        levels_fill = np.linspace(-vmax, vmax, 17)
        for ci, lag in enumerate(DAY_LAGS):
            ax = axes[ri, ci]
            setup_map(ax)
            if lag not in comp_anom[lev]:
                continue

            cf = ax.contourf(lons, lats, comp_anom[lev][lag], levels=levels_fill,
                             cmap=CMAP_DIV, transform=PROJ, extend="both", zorder=2)

            # Level-specific contours
            if lev == 200:
                ax.contour(lons, lats, comp_raw[200][lag], levels=[12520],
                           colors="#1A237E", linewidths=2.0, transform=PROJ, zorder=7)
            elif lev == 500:
                ax.contour(lons, lats, comp_raw[500][lag], levels=[5880],
                           colors="#8B1A1A", linewidths=2.0, transform=PROJ, zorder=7)
                ax.contour(lons, lats, comp_raw[200][lag], levels=[12520],
                           colors="#1A237E", linewidths=1.5, linestyles="--",
                           transform=PROJ, zorder=7)

            # WAF
            psi = z_to_psi(comp_anom[lev][lag], lats)
            fx, fy = compute_waf(psi, u_clim_ja[lev], v_clim_ja[lev],
                                  lats, lons, lev)
            mag = np.sqrt(fx**2 + fy**2)
            vm = mag[mag > 0]
            if len(vm) > 0:
                mask_waf = mag > np.nanpercentile(vm, 75)
                fx_p = np.where(mask_waf, fx, 0)
                fy_p = np.where(mask_waf, fy, 0)
                ax.quiver(lons[::skip], lats[::skip],
                          fx_p[::skip, ::skip], fy_p[::skip, ::skip],
                          transform=PROJ, scale=waf_scale, width=0.004,
                          headwidth=3, headlength=3,
                          color="#333", alpha=0.8, zorder=8)

            for nm, (lb, lt, cl) in BOXES.items():
                ax.add_patch(Rectangle((lb[0], lt[0]), lb[1]-lb[0], lt[1]-lt[0],
                                        fill=False, lw=0.8, ec=cl,
                                        transform=PROJ, zorder=9))

            fw = "bold" if lag == 0 else "normal"
            if ri == 0:
                ax.set_title(f"{lag:+d}d (n={nev[lag]})", fontsize=13,
                             fontweight=fw, pad=4)
            if ci == 0:
                ax.text(-0.06, 0.5, row_label, transform=ax.transAxes,
                        fontsize=14, fontweight="bold", va="center", rotation=90)

    for ext in ["png", "pdf"]:
        p = f"{QUALITY_OUT}/Fig_VON_Z200Z500_composite_evolution.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
