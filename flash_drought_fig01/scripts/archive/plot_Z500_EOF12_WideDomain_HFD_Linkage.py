#!/usr/bin/env python3
"""Z500 EOF1/EOF2 over 90-150E, 15-60N and HFD linkage."""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import apply_style, CMAP_DIV, PROJ, despine, RC

apply_style()
plt.rcParams.update({
    "font.size": 14, "axes.labelsize": 14, "axes.titlesize": 15,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14,
})

G = 9.80665
YEAR0, YEAR1 = 1982, 2023
DOMAIN = [90, 150, 15, 60]
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
OUTDIR = f"{BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
Z500_FILE = f"{BASE}/003.Heatwave_Prcp/000.data/00.KMA_base/ERA5_land/ERA5-z500_pentad_19802024.nc"
HFD_FILE = f"{BASE}/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc"
REGIONS = {
    "Korea": {"lat": slice(33, 38), "lon": slice(125, 130)},
    "Japan": {"lat": slice(30, 40), "lon": slice(130, 142)},
}
BOXES = {
    "Korea": ([125, 130], [33, 38], "#0D47A1"),
    "Japan": ([130, 142], [30, 40], "#1B5E20"),
}


def detrend(y, x):
    y = np.asarray(y, dtype=float); x = np.asarray(x, dtype=float)
    out = np.full_like(y, np.nan)
    m = np.isfinite(y) & np.isfinite(x)
    sl, ic, *_ = stats.linregress(x[m], y[m])
    out[m] = y[m] - (sl * x[m] + ic)
    return out


def zscore(y):
    y = np.asarray(y, dtype=float)
    return (y - np.nanmean(y)) / np.nanstd(y, ddof=1)


def corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    r, p = stats.pearsonr(np.asarray(x)[m], np.asarray(y)[m])
    return r, p


def hfd_duration():
    ds = xr.open_dataset(HFD_FILE)
    hfd = ds.HFD.sel(time=slice(f"{YEAR0}", f"{YEAR1}")).load()
    ds.close()
    times = pd.to_datetime(hfd.time.values)
    ja = (times.month >= 7) & (times.month <= 8)
    hfd_ja = hfd.isel(time=ja)
    hfd_times = times[ja]
    years = np.arange(YEAR0, YEAR1 + 1)
    out = {}
    for rn, bx in REGIONS.items():
        h = hfd_ja.sel(lat=bx["lat"], lon=bx["lon"])
        vals = []
        for y in years:
            vals.append((h.isel(time=hfd_times.year == y).values > 0.5).sum(0).mean())
        out[rn] = np.asarray(vals, dtype=float)
    return years, out


def eof12():
    ds = xr.open_dataset(Z500_FILE)
    z = (ds.z.sel(time=slice(f"{YEAR0}", f"{YEAR1}"),
                 lat=slice(DOMAIN[2], DOMAIN[3]),
                 lon=slice(DOMAIN[0], DOMAIN[1])) / G).load()
    ds.close()
    t = pd.to_datetime(z.time.values)
    ja = (t.month >= 7) & (t.month <= 8)
    annual = z.isel(time=ja).groupby("time.year").mean("time").sel(year=slice(YEAR0, YEAR1))
    years = annual.year.values.astype(int)
    lats, lons = annual.lat.values, annual.lon.values
    x = annual.values.astype(float)
    clim = np.nanmean(x, axis=0)
    anom = x - clim
    nt, ny, nx = anom.shape
    flat = anom.reshape(nt, ny * nx)
    valid = np.isfinite(flat).all(axis=0)
    weights = np.sqrt(np.cos(np.deg2rad(lats)))[:, None] * np.ones((ny, nx))
    xw = flat[:, valid] * weights.reshape(ny * nx)[valid][None, :]
    xw -= xw.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(xw, full_matrices=False)

    pcs, pats, vfs = [], [], []
    for k in range(2):
        pc = u[:, k] * s[k]
        pc = (pc - pc.mean()) / pc.std(ddof=1)
        pat_flat = np.full(ny * nx, np.nan)
        for idx in np.where(valid)[0]:
            sl, *_ = stats.linregress(pc, flat[:, idx])
            pat_flat[idx] = sl
        pat = pat_flat.reshape(ny, nx)
        anchor = pat[(lats >= 33) & (lats <= 43)][:, (lons >= 115) & (lons <= 145)]
        if np.nanmean(anchor) < 0:
            pc *= -1
            pat *= -1
        pcs.append(pc)
        pats.append(pat)
        vfs.append((s[k] ** 2) / np.sum(s ** 2))
    return years, lats, lons, clim, np.asarray(pats), np.asarray(pcs), np.asarray(vfs)


def setup_map(ax):
    ax.set_extent(DOMAIN, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F5F3EE", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white", zorder=0)
    ax.coastlines("50m", linewidth=0.65, color="#333333", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.45, edgecolor="#555555", zorder=5)
    ax.set_xticks([90, 105, 120, 135, 150], crs=PROJ)
    ax.set_yticks([15, 30, 45, 60], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=14, length=4, width=0.8)
    gl = ax.gridlines(draw_labels=False, linewidth=0.25, color="#BEBEBE", alpha=0.5)
    gl.xlocator = mticker.FixedLocator([90, 105, 120, 135, 150])
    gl.ylocator = mticker.FixedLocator([15, 30, 45, 60])


def main():
    years, lats, lons, clim, pats, pcs, vfs = eof12()
    hy, hfd = hfd_duration()
    assert np.array_equal(years, hy)

    fig = plt.figure(figsize=(15.5, 12.0))
    gs = fig.add_gridspec(3, 2, left=0.055, right=0.985, top=0.965, bottom=0.065,
                          hspace=0.43, wspace=0.18,
                          height_ratios=[1.0, 0.82, 0.82])
    vmax = 30
    levels = np.linspace(-vmax, vmax, 17)

    for k in range(2):
        ax = fig.add_subplot(gs[0, k], projection=PROJ)
        setup_map(ax)
        cf = ax.contourf(lons, lats, pats[k], levels=levels, cmap=CMAP_DIV,
                         transform=PROJ, extend="both", zorder=2)
        ax.contour(lons, lats, pats[k], levels=np.arange(-30, 35, 10),
                   colors="#222222", linewidths=0.62, transform=PROJ, zorder=6)
        cs = ax.contour(lons, lats, clim, levels=[5880], colors="#8B1A1A",
                        linewidths=1.5, transform=PROJ, zorder=8)
        ax.clabel(cs, fmt={5880: "5880 gpm"}, fontsize=12, inline=True)
        for name, (lonb, latb, col) in BOXES.items():
            ax.add_patch(Rectangle((lonb[0], latb[0]), lonb[1] - lonb[0], latb[1] - latb[0],
                                   fill=False, lw=1.15, ec=col, transform=PROJ, zorder=9))
        ax.set_title(f"({chr(97+k)}) Z500 EOF{k+1} pattern ({vfs[k]*100:.1f}%)",
                     loc="left", fontweight="bold", pad=5)
        cax = inset_axes(ax, width="76%", height="4.2%", loc="lower center",
                         bbox_to_anchor=(0, -0.145, 1, 1),
                         bbox_transform=ax.transAxes, borderpad=0)
        cb = fig.colorbar(cf, cax=cax, orientation="horizontal", extend="both")
        cb.set_ticks([-30, -15, 0, 15, 30])
        cb.set_label("gpm per 1 SD PC", fontsize=14, labelpad=1)
        cb.ax.tick_params(labelsize=14)

    for k in range(2):
        ax = fig.add_subplot(gs[1, k])
        pc = pcs[k]
        ax.bar(years, pc, color=np.where(pc >= 0, "#C62828", "#1565C0"),
               alpha=0.78, width=0.78)
        sm = pd.Series(pc, index=years).rolling(5, center=True, min_periods=2).mean()
        ax.plot(sm.index, sm.values, color="#111111", lw=2.0)
        ax.axhline(0, color="#888888", lw=0.75)
        ax.set_xlim(YEAR0 - 0.8, YEAR1 + 0.8)
        ax.set_ylabel("Standardized PC")
        ax.set_title(f"({chr(99+k)}) PC{k+1} time series", loc="left",
                     fontweight="bold", pad=5)
        ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
        despine(ax)

    for k in range(2):
        ax = fig.add_subplot(gs[2, k])
        pc = pcs[k]
        pcd = detrend(pc, years)
        for rn, col in [("Korea", RC["Korea"]), ("Japan", RC["Japan"])]:
            y = hfd[rn]
            rr, pr = corr(pc, y)
            rd, pd_ = corr(pcd, detrend(y, years))
            zy = zscore(y)
            sm = pd.Series(zy, index=years).rolling(5, center=True, min_periods=2).mean()
            ax.plot(years, zy, color=col, lw=1.1, alpha=0.36)
            ax.plot(sm.index, sm.values, color=col, lw=2.5,
                    label=f"{rn} dur. r={rr:.2f}/{rd:.2f}")
        pcsm = pd.Series(pc, index=years).rolling(5, center=True, min_periods=2).mean()
        ax.plot(pcsm.index, pcsm.values, color="#111111", lw=2.0, ls="--",
                label=f"PC{k+1} 5-yr")
        ax.axhline(0, color="#BBBBBB", lw=0.65)
        ax.set_xlim(YEAR0 - 0.8, YEAR1 + 0.8)
        ax.set_xlabel("Year")
        ax.set_ylabel("Standardized value")
        ax.set_title(f"({chr(101+k)}) PC{k+1} vs HFD duration", loc="left",
                     fontweight="bold", pad=5)
        ax.legend(loc="lower left", frameon=False, fontsize=14, handlelength=1.6)
        ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.55)
        despine(ax)

    for ext in ["png", "pdf"]:
        path = f"{OUTDIR}/Fig_Z500_EOF12_WideDomain_HFD_Linkage_1982_2023.{ext}"
        fig.savefig(path)
        print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
