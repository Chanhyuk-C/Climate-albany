#!/usr/bin/env python3
"""VON mechanism sequence + WAF (3 levels).
(a) Regional anomaly time series
(b) SAH/WNPSH/Overlap coverage
Row 2: Z200 + WAF200
Row 3: Z500 + WAF500
Row 4: Z850 + WAF850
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
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14,
                     "xtick.labelsize": 12, "ytick.labelsize": 12})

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
LEVELS = [200, 500, 850]

DIAG_BOXES = {
    "Ural-Siberia (Z500)": {"lat": (55, 70), "lon": (55, 95), "level": "z500", "color": "#6A1B9A"},
    "SAH core (Z200)":   {"lat": (25, 40), "lon": (60, 100), "level": "z200", "color": "#1A237E"},
    "Korea-Japan (Z500)": {"lat": (30, 42), "lon": (120, 145), "level": "z500", "color": "#1B5E20"},
}

FULL_LAGS = list(range(-8, 5))
MAP_LAGS = [-8, -6, -4, -2, 0, 2, 4]


def setup_map(ax):
    ax.set_extent(MAP_DOMAIN, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F5F3EE", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white", zorder=0)
    ax.coastlines("50m", linewidth=0.5, color="#333", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.3,
                   edgecolor="#777", zorder=5)
    ax.set_xticks([-40, 0, 40, 80, 120, 160], crs=PROJ)
    ax.set_yticks([20, 40, 60], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(mticker.NullFormatter())
    ax.tick_params(labelsize=11, length=3, width=0.6)


def find_bnd(z_field, thresh, lats, lons, lat_s, lat_n, side):
    lat_mask = (lats <= lat_n) & (lats >= lat_s)
    r = z_field[lat_mask]
    mk = r >= thresh
    if not mk.any():
        return np.nan
    bnds = []
    for ri in range(mk.shape[0]):
        row = mk[ri]
        if row.any():
            if side == "east":
                bnds.append(lons[np.where(row)[0][-1]])
            else:
                bnds.append(lons[np.where(row)[0][0]])
    return np.mean(bnds) if bnds else np.nan


def weighted_mean_box(field, lats, lons, lat_range, lon_range):
    lat_mask = (lats >= lat_range[0]) & (lats <= lat_range[1])
    lon_mask = (lons >= lon_range[0]) & (lons <= lon_range[1])
    sub = field[np.ix_(lat_mask, lon_mask)]
    w = np.cos(np.deg2rad(lats[lat_mask]))[:, None]
    w = np.broadcast_to(w, sub.shape)
    return float(np.nansum(sub * w) / np.nansum(w))


def compute_waf(psi_anom, u_clim, v_clim, lats, lons, p_hPa):
    if lats[0] > lats[-1]:
        psi_anom = psi_anom[::-1]
        u_clim = u_clim[::-1]
        v_clim = v_clim[::-1]
        lats_asc = lats[::-1]
        flipped = True
    else:
        lats_asc = lats
        flipped = False
    ny, nx = psi_anom.shape
    lat_r = np.deg2rad(lats_asc)
    lon_r = np.deg2rad(lons)
    coslat = np.cos(lat_r)[:, None] * np.ones((ny, nx))
    coslat = np.maximum(coslat, 0.1)
    dy = np.gradient(lat_r) * a_earth
    dx = np.gradient(lon_r) * a_earth * coslat
    dpsi_dx = np.gradient(psi_anom, axis=1) / dx
    dpsi_dy = np.gradient(psi_anom, axis=0) / dy[:, None]
    d2psi_dx2 = np.gradient(dpsi_dx, axis=1) / dx
    d2psi_dy2 = np.gradient(dpsi_dy, axis=0) / dy[:, None]
    d2psi_dxdy = np.gradient(dpsi_dx, axis=0) / dy[:, None]
    spd = np.sqrt(u_clim**2 + v_clim**2) + 1e-10
    p_coeff = (p_hPa / 1000.0) * coslat / (2.0 * spd)
    Fx = p_coeff * (u_clim * (dpsi_dx**2 - psi_anom * d2psi_dx2) +
                    v_clim * (dpsi_dx * dpsi_dy - psi_anom * d2psi_dxdy))
    Fy = p_coeff * (u_clim * (dpsi_dx * dpsi_dy - psi_anom * d2psi_dxdy) +
                    v_clim * (dpsi_dy**2 - psi_anom * d2psi_dy2))
    if flipped:
        Fx = Fx[::-1]; Fy = Fy[::-1]
    Fx = np.where(np.isfinite(Fx), Fx, 0)
    Fy = np.where(np.isfinite(Fy), Fy, 0)
    mag = np.sqrt(Fx**2 + Fy**2)
    valid_mag = mag[mag > 0]
    if len(valid_mag) > 0:
        cap = np.nanpercentile(valid_mag, 99)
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
    print("Loading data (Z/U/V at 200/500/850)...", flush=True)

    data_store = {lev: {"z": [], "u": [], "v": []} for lev in LEVELS}
    all_dates, all_pidx, all_von, all_voe = [], [], [], []

    for year in years:
        print(f"  {year}", end=" ", flush=True)
        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        sel = dict(level=LEVELS, latitude=slice(80, 5), longitude=slice(-65, 180),
                   time=slice(f"{year}-06-01", f"{year}-09-30"))
        zd = ds["z"].sel(**sel).load()
        ud = ds["u"].sel(**sel).load()
        vd = ds["v"].sel(**sel).load()
        ds.close()
        lats = zd.latitude.values; lons = zd.longitude.values
        td = pd.to_datetime(zd.time.values)
        ps = pd.Timestamp(f"{year}-06-01"); pidx = 0
        while ps <= pd.Timestamp(f"{year}-09-25"):
            pe = ps + pd.Timedelta(days=4)
            m = (td >= ps) & (td <= pe)
            if m.sum() == 0:
                ps += pd.Timedelta(days=5); pidx += 1; continue
            zp = zd.isel(time=m).mean("time")
            up = ud.isel(time=m).mean("time")
            vp = vd.isel(time=m).mean("time")
            for lev in LEVELS:
                data_store[lev]["z"].append((zp.sel(level=lev) / G).values)
                data_store[lev]["u"].append(up.sel(level=lev).values)
                data_store[lev]["v"].append(vp.sel(level=lev).values)
            all_dates.append(ps); all_pidx.append(pidx)
            z2 = data_store[200]["z"][-1]; z5 = data_store[500]["z"][-1]
            # VON
            lm = (lons >= VON_W) & (lons <= VON_E)
            ov = (z2[:, lm] >= SAH_TH) & (z5[:, lm] >= WNP_TH)
            if ov.any():
                ra = ov.any(axis=1); ni = np.where(ra)[0]
                all_von.append(lats[ni[0]] if len(ni) > 0 else np.nan)
            else:
                all_von.append(np.nan)
            # VOE
            sah_e = find_bnd(z2, SAH_TH, lats, lons, 30, 40, "east")
            wnp_w = find_bnd(z5, WNP_TH, lats, lons, 30, 40, "west")
            all_voe.append(sah_e - wnp_w if np.isfinite(sah_e) and np.isfinite(wnp_w) else np.nan)
            ps += pd.Timedelta(days=5); pidx += 1
    print()

    for lev in LEVELS:
        for k in ["z", "u", "v"]:
            data_store[lev][k] = np.array(data_store[lev][k])
    all_dates = np.array(all_dates); all_pidx = np.array(all_pidx)
    all_von = np.array(all_von); all_voe = np.array(all_voe)
    nt = len(all_dates)
    ny, nx = data_store[200]["z"][0].shape[0], data_store[200]["z"][0].shape[1]
    # fix shape
    ny, nx = data_store[200]["z"].shape[1], data_store[200]["z"].shape[2]

    # Pentad clim & anomaly
    print("Computing anomaly...", flush=True)
    z_anom = {}
    z_clim = {}
    for lev in LEVELS:
        clim_map = {}
        for pi in np.unique(all_pidx):
            mk = all_pidx == pi
            clim_map[pi] = np.nanmean(data_store[lev]["z"][mk], axis=0)
        anom = np.full_like(data_store[lev]["z"], np.nan)
        for t in range(nt):
            anom[t] = data_store[lev]["z"][t] - clim_map[all_pidx[t]]
        yrf = np.array([d.year + (d.month - 1) / 12.0 for d in all_dates])
        for j in range(ny):
            for i in range(nx):
                y = anom[:, j, i]; m = np.isfinite(y)
                if m.sum() >= 3:
                    sl, ic, *_ = stats.linregress(yrf[m], y[m])
                    anom[m, j, i] = y[m] - (sl * yrf[m] + ic)
        z_anom[lev] = anom

    ja = np.array([d.month in [7, 8] for d in all_dates])
    u_clim = {lev: np.nanmean(data_store[lev]["u"][ja], axis=0) for lev in LEVELS}
    v_clim = {lev: np.nanmean(data_store[lev]["v"][ja], axis=0) for lev in LEVELS}

    # VON-only
    voe_ja = all_voe[ja]
    voe_q67 = np.nanpercentile(voe_ja[np.isfinite(voe_ja)], 67)
    von_high = ja & (all_von >= 33)
    voe_high = ja & (all_voe >= voe_q67)
    von_only = von_high & ~voe_high
    ei = np.where(von_only)[0]
    print(f"VON-only events: {len(ei)}")

    # Diagnostic time series
    print("Computing diagnostics...", flush=True)
    diag_ts = {}
    for bname, binfo in DIAG_BOXES.items():
        arr = z_anom[200] if binfo["level"] == "z200" else z_anom[500]
        ts = []
        for lag in FULL_LAGS:
            ve = [idx + lag for idx in ei if 0 <= idx + lag < nt]
            if ve:
                ts.append(np.mean([weighted_mean_box(arr[v], lats, lons,
                                                      binfo["lat"], binfo["lon"]) for v in ve]))
            else:
                ts.append(np.nan)
        diag_ts[bname] = np.array(ts)

    sah_cov, wnp_cov, ov_cov = [], [], []
    sah_east_ts, wnp_west_ts = [], []
    for lag in FULL_LAGS:
        ve = [idx + lag for idx in ei if 0 <= idx + lag < nt]
        if not ve:
            sah_cov.append(np.nan); wnp_cov.append(np.nan); ov_cov.append(np.nan)
            sah_east_ts.append(np.nan); wnp_west_ts.append(np.nan)
            continue
        sf, wf, of, se_list, ww_list = [], [], [], [], []
        for v in ve:
            lm2 = (lats >= 30) & (lats <= 42); lm3 = (lons >= 115) & (lons <= 145)
            z2s = data_store[200]["z"][v][np.ix_(lm2, lm3)]
            z5s = data_store[500]["z"][v][np.ix_(lm2, lm3)]
            sf.append((z2s >= SAH_TH).mean() * 100)
            wf.append((z5s >= WNP_TH).mean() * 100)
            of.append(((z2s >= SAH_TH) & (z5s >= WNP_TH)).mean() * 100)
            # Boundary positions at 30-40N
            se = find_bnd(data_store[200]["z"][v], SAH_TH, lats, lons, 30, 40, "east")
            ww = find_bnd(data_store[500]["z"][v], WNP_TH, lats, lons, 30, 40, "west")
            se_list.append(se); ww_list.append(ww)
        sah_cov.append(np.mean(sf)); wnp_cov.append(np.mean(wf)); ov_cov.append(np.mean(of))
        sah_east_ts.append(np.nanmean(se_list)); wnp_west_ts.append(np.nanmean(ww_list))

    # ==================================================================
    # PLOT: 4 rows (ts + Z200 + Z500 + Z850) x 7 cols
    # ==================================================================
    print("Plotting...", flush=True)
    fig = plt.figure(figsize=(38, 13))
    gs = fig.add_gridspec(4, 7, left=0.03, right=0.99, top=0.97, bottom=0.03,
                          hspace=0.25, wspace=0.03,
                          height_ratios=[0.55, 1.0, 1.0, 1.0])

    lag_days = [l * 5 for l in FULL_LAGS]
    skip = 4

    # (a) Regional anomaly
    ax = fig.add_subplot(gs[0, :4])
    for bname, binfo in DIAG_BOXES.items():
        ax.plot(lag_days, diag_ts[bname], color=binfo["color"], lw=2.5,
                marker="o", markersize=5, label=bname)
    ax.axhline(0, color="#999", lw=0.8)
    ax.axvline(0, color="#E67E22", lw=2, ls="--", alpha=0.7, label="VON onset")
    ax.set_xlabel("Lag (days)"); ax.set_ylabel("Anomaly (gpm)")
    ax.set_title("(a) VON-only: Regional anomaly sequence", loc="left",
                 fontweight="bold", pad=5)
    ax.legend(fontsize=10, ncol=2, loc="upper left", frameon=False)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # (b) Boundary positions + overlap coverage
    ax = fig.add_subplot(gs[0, 4:])
    ax.plot(lag_days, sah_east_ts, color="#1A237E", lw=2.5, marker="s", markersize=5,
            label="SAH east bnd. (30-40\u00b0N)")
    ax.plot(lag_days, wnp_west_ts, color="#B71C1C", lw=2.5, marker="o", markersize=5,
            label="WNPSH west bnd. (30-40\u00b0N)")
    ax.axvline(0, color="#E67E22", lw=2, ls="--", alpha=0.7)
    ax.set_xlabel("Lag (days)"); ax.set_ylabel("Boundary longitude (\u00b0E)")
    ax.set_title("(b) SAH/WNPSH boundary positions", loc="left",
                 fontweight="bold", pad=5)
    # Overlap coverage on twin axis
    ax2 = ax.twinx()
    ax2.fill_between(lag_days, 0, ov_cov, color="#E65100", alpha=0.25)
    ax2.plot(lag_days, ov_cov, color="#E65100", lw=2, marker="D", markersize=4,
             label="Overlap coverage (%)")
    ax2.set_ylabel("Overlap (%)", color="#E65100")
    ax2.tick_params(axis="y", colors="#E65100")
    ax2.spines["top"].set_visible(False)
    # Combined legend
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper left", frameon=False)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # Map rows: Z200, Z500, Z850
    level_cfg = [
        (200, 30, "Z200+WAF", [12520], "#1A237E", "-"),
        (500, 25, "Z500+WAF", [5880],  "#8B1A1A", "-"),
        (850, 15, "Z850+WAF", [],      None,      None),
    ]
    waf_scales = {200: 25, 500: 10, 850: 15}

    for ri, (lev, vmax, row_label, contour_vals, contour_color, contour_ls) in enumerate(level_cfg):
        levels_fill = np.linspace(-vmax, vmax, 17)
        for mi, lag in enumerate(MAP_LAGS):
            ax = fig.add_subplot(gs[ri + 1, mi], projection=PROJ)
            setup_map(ax)
            ve = [idx + lag for idx in ei if 0 <= idx + lag < nt]
            if not ve:
                continue
            comp_z = np.nanmean(z_anom[lev][ve], axis=0)
            comp_zr = np.nanmean(data_store[lev]["z"][ve], axis=0)

            cf = ax.contourf(lons, lats, comp_z, levels=levels_fill, cmap=CMAP_DIV,
                             transform=PROJ, extend="both", zorder=2)

            # Level-specific contours
            if lev == 200:
                ax.contour(lons, lats, comp_zr, levels=[12520], colors="#1A237E",
                           linewidths=2.0, transform=PROJ, zorder=7)
            elif lev == 500:
                ax.contour(lons, lats, comp_zr, levels=[5880], colors="#8B1A1A",
                           linewidths=2.0, transform=PROJ, zorder=7)
                comp_z2r = np.nanmean(data_store[200]["z"][ve], axis=0)
                ax.contour(lons, lats, comp_z2r, levels=[12520], colors="#1A237E",
                           linewidths=1.5, linestyles="--", transform=PROJ, zorder=7)

            # WAF
            psi = z_to_psi(comp_z, lats)
            fx, fy = compute_waf(psi, u_clim[lev], v_clim[lev], lats, lons, lev)
            mag = np.sqrt(fx**2 + fy**2)
            valid_mag = mag[mag > 0]
            if len(valid_mag) > 0:
                mask_waf = mag > np.nanpercentile(valid_mag, 75)
                fx_p = np.where(mask_waf, fx, 0)
                fy_p = np.where(mask_waf, fy, 0)
                ax.quiver(lons[::skip], lats[::skip],
                          fx_p[::skip, ::skip], fy_p[::skip, ::skip],
                          transform=PROJ, scale=waf_scales[lev], width=0.004,
                          headwidth=3, headlength=3,
                          color="#333", alpha=0.8, zorder=8)

            # Diag boxes
            for bname, binfo in DIAG_BOXES.items():
                lr, lo = binfo["lat"], binfo["lon"]
                ax.add_patch(Rectangle((lo[0], lr[0]), lo[1]-lo[0], lr[1]-lr[0],
                                        fill=False, lw=1.0, ec=binfo["color"],
                                        ls="--", transform=PROJ, zorder=9))

            ds_str = f"{lag*5:+d}d" if lag != 0 else "0d"
            fw = "bold" if lag == 0 else "normal"
            ax.set_title(f"{ds_str}", fontsize=12, fontweight=fw, pad=3)
            if mi == 0:
                ax.text(-0.06, 0.5, row_label, transform=ax.transAxes,
                        fontsize=13, fontweight="bold", va="center", rotation=90)

    for ext in ["png", "pdf"]:
        p = f"{QUALITY_OUT}/Fig_VON_mechanism_sequence.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
