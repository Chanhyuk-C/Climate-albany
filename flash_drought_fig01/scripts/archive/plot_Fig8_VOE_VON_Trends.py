#!/usr/bin/env python3
"""VOE/VON long-term trend analysis (v3: refined panels).
(a) SAH east + WNPSH west boundary convergence at 30-40N
(b) SAH northernmost latitude in 115-145E corridor
(c) VOE = SAH east - WNPSH west (gap/overlap regime)
(d) VON frequency time series + trend
(e) VOE vs SE China HFD (normalized overlay)
(f) VON freq vs Korea+Japan HFD (normalized overlay)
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
import matplotlib.patheffects as pe
from fig_style_refined import *
import warnings; warnings.filterwarnings("ignore")

apply_style()
plt.rcParams.update({
    "font.size": 14, "axes.labelsize": 14, "axes.titlesize": 15,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 12,
})

G = 9.80665
YEAR0, YEAR1 = 1982, 2024
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
U_DIR = "/data1/ERA5/pressure_level/daily_1.0/u_component_of_wind"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
HFD_FILE = BASE + "/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc"
OUTD = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
QUALITY_OUT = OUTD + "/FINAL_QUALITY"
SAH_TH, WNP_TH = 12520, 5880
VON_W, VON_E = 115, 145

HFD_R = {
    "SE China": {"lat": slice(22, 32), "lon": slice(105, 122)},
    "Korea":    {"lat": slice(33, 38), "lon": slice(125, 130)},
    "Japan":    {"lat": slice(30, 40), "lon": slice(130, 142)},
}


def roll_lon(da):
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da.sel(longitude=slice(-80, 180))


def find_bnd(z_field, thresh, lats, lons, lat_s, lat_n, side, lon_w, lon_e):
    lat_mask = (lats <= lat_n) & (lats >= lat_s)
    lon_mask = (lons >= lon_w) & (lons <= lon_e)
    r = z_field[np.ix_(lat_mask, lon_mask)]; ll = lons[lon_mask]
    mk = r >= thresh
    if not mk.any(): return np.nan
    bnds = []
    for ri in range(mk.shape[0]):
        row = mk[ri]
        if row.any():
            if side == "east": bnds.append(ll[np.where(row)[0][-1]])
            else: bnds.append(ll[np.where(row)[0][0]])
    return np.mean(bnds) if bnds else np.nan


def compute_event_durations(act):
    d = np.diff(np.concatenate(([0], act.astype(int), [0])))
    starts = np.where(d == 1)[0]; ends = np.where(d == -1)[0]
    return ends - starts


def smooth5(arr, years):
    return pd.Series(arr, index=years).rolling(5, center=True, min_periods=2).mean()


def sig_str(p):
    if p < 0.001: return "***"
    if p < 0.01: return "**"
    if p < 0.05: return "*"
    return ""



def compute_eaji(year, DAILY, U_DIR):
    """Compute EAJI for a given year, handling different data sources."""
    import glob
    u200 = None
    # Try 1: prior file
    prior = f"{DAILY}/ERA5davg_{year}.nc"
    if os.path.exists(prior):
        ds = xr.open_dataset(prior)
        if 'u' in ds.data_vars:
            ja = ds.time.sel(time=slice(f"{year}-07-01", f"{year}-08-31"))
            if len(ja) > 0:
                u200 = ds.u.sel(level=200, latitude=slice(60, 5),
                               time=slice(f"{year}-07-01", f"{year}-08-31")).load().mean("time")
                u200 = u200.assign_coords(longitude=((u200.longitude + 180) % 360) - 180).sortby("longitude")
        ds.close()
    # Try 2: separate U wind files
    if u200 is None:
        u_files = sorted(glob.glob(f"{U_DIR}/ERA5d_{year}07*.nc") +
                         glob.glob(f"{U_DIR}/ERA5d_{year}08*.nc"))
        if u_files:
            u_list = []
            for f in u_files:
                ds = xr.open_dataset(f)
                u_tmp = ds.u.sel(level=200, latitude=slice(60, 5)).squeeze()
                u_tmp = u_tmp.assign_coords(longitude=((u_tmp.longitude + 180) % 360) - 180).sortby("longitude")
                u_list.append(u_tmp.values)
                ds.close()
            u200_mean = np.nanmean(u_list, axis=0)
            # Need lat/lon from last file
            ds = xr.open_dataset(u_files[0])
            u_tmp = ds.u.sel(level=200, latitude=slice(60, 5)).squeeze()
            u_tmp = u_tmp.assign_coords(longitude=((u_tmp.longitude + 180) % 360) - 180).sortby("longitude")
            lat_u = u_tmp.latitude.values; lon_u = u_tmp.longitude.values
            ds.close()
            # Filter to common domain (some files may have different grid)
            lat_m = (lat_u >= 25) & (lat_u <= 55)
            lon_m = (lon_u >= 120) & (lon_u <= 150)
            u200_sub = u200_mean[lat_m][:, lon_m] if u200_mean.shape[0] > 100 else u200_mean[np.ix_(lat_m, lon_m)]
            nb = (lat_u[lat_m] >= 40) & (lat_u[lat_m] <= 50)
            sb = (lat_u[lat_m] >= 30) & (lat_u[lat_m] <= 40)
            if nb.any() and sb.any():
                wn = np.cos(np.deg2rad(lat_u[lat_m][nb]))
                ws = np.cos(np.deg2rad(lat_u[lat_m][sb]))
                # lon_m already applied
                un = u200_sub[nb].mean(axis=1).astype(np.float64)
                us = u200_sub[sb].mean(axis=1).astype(np.float64)
                if not np.isnan(un).all():
                    return float(np.average(un, weights=wn) - np.average(us, weights=ws))
            return np.nan
    if u200 is None:
        return np.nan
    # Compute EAJI from u200 DataArray
    ul = u200.latitude.values; uo = u200.longitude.values
    eaji_lon = (uo >= 120) & (uo <= 150)
    n_box = (ul >= 40) & (ul <= 50); s_box = (ul >= 30) & (ul <= 40)
    wt_n = np.cos(np.deg2rad(ul[n_box])); wt_s = np.cos(np.deg2rad(ul[s_box]))
    un = u200.values[n_box][:, eaji_lon].mean(axis=1).astype(np.float64)
    us = u200.values[s_box][:, eaji_lon].mean(axis=1).astype(np.float64)
    if np.isnan(un).all():
        return np.nan
    return float(np.average(un, weights=wt_n) - np.average(us, weights=wt_s))

def main():
    years = np.arange(YEAR0, YEAR1 + 1)

    # ================================================================
    # DATA
    # ================================================================
    print("Computing SAH/WNPSH boundaries, VOE, VON...", flush=True)
    sah_east_ann, wnp_west_ann, voe_ann_list = [], [], []
    sah_north_ann = []
    von_pent_vals = []

    for year in years:
        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        data = roll_lon(ds["z"].sel(level=[200, 500], latitude=slice(80, 5),
                                     time=slice(f"{year}-07-01", f"{year}-08-31")).load())
        ds.close()
        lats_d = data.latitude.values; lons_d = data.longitude.values
        td = pd.to_datetime(data.time.values)

        yr_sah_e, yr_wnp_w, yr_sah_n, yr_von = [], [], [], []
        ps = pd.Timestamp(f"{year}-07-01")
        while ps <= pd.Timestamp(f"{year}-08-26"):
            pe = ps + pd.Timedelta(days=4)
            m = (td >= ps) & (td <= pe)
            if m.sum() == 0:
                ps += pd.Timedelta(days=5); continue
            p = data.isel(time=m).mean("time")
            z2 = (p.sel(level=200) / G).values
            z5 = (p.sel(level=500) / G).values

            sah_e = find_bnd(z2, SAH_TH, lats_d, lons_d, 30, 40, "east", 40, 160)
            wnp_w = find_bnd(z5, WNP_TH, lats_d, lons_d, 30, 40, "west", 90, 160)
            yr_sah_e.append(sah_e)
            yr_wnp_w.append(wnp_w)

            lm = (lons_d >= VON_W) & (lons_d <= VON_E)
            sah_mask = z2[:, lm] >= SAH_TH
            if sah_mask.any():
                ra = sah_mask.any(axis=1); ni = np.where(ra)[0]
                yr_sah_n.append(lats_d[ni[0]] if len(ni) > 0 else np.nan)
            else:
                yr_sah_n.append(np.nan)

            ov = (z2[:, lm] >= SAH_TH) & (z5[:, lm] >= WNP_TH)
            von_val = np.nan
            if ov.any():
                ra = ov.any(axis=1); ni = np.where(ra)[0]
                if len(ni) > 0: von_val = lats_d[ni[0]]
            yr_von.append(von_val)
            ps += pd.Timedelta(days=5)

        sah_east_ann.append(np.nanmean(yr_sah_e))
        wnp_west_ann.append(np.nanmean(yr_wnp_w))
        voe_ann_list.append(np.nanmean(np.array(yr_sah_e) - np.array(yr_wnp_w)))
        sah_north_ann.append(np.nanmean(yr_sah_n))
        von_pent_vals.append(yr_von)
        if year % 10 == 0: print(f"  {year}", flush=True)

    sah_east = np.array(sah_east_ann)
    wnp_west = np.array(wnp_west_ann)
    voe_ann = np.array(voe_ann_list)
    sah_north = np.array(sah_north_ann)
    von_freq_ann = np.array([sum(1 for x in v if np.isfinite(x) and x >= 33)
                              for v in von_pent_vals], dtype=float)

    # ================================================================
    # HFD
    # ================================================================
    print("Loading HFD...", flush=True)
    ds = xr.open_dataset(HFD_FILE)
    hfd = ds["HFD"].sel(time=slice(f"{YEAR0}", f"{YEAR1}")).load(); ds.close()
    times = pd.to_datetime(hfd.time.values)
    ja = (times.month >= 7) & (times.month <= 8)
    hfd_ja = hfd.isel(time=ja); ja_times = times[ja]

    hfd_freq = {}
    for rn, bx in HFD_R.items():
        h = hfd_ja.sel(lat=bx["lat"], lon=bx["lon"])
        ny_h, nx_h = len(h.lat), len(h.lon)
        fl = []
        for yr in years:
            arr = h.isel(time=ja_times.year == yr).values
            act = arr > 0.5
            nt_ev = 0
            for j in range(ny_h):
                for i in range(nx_h):
                    durs = compute_event_durations(act[:, j, i])
                    nt_ev += len(durs)
            fl.append(nt_ev / (ny_h * nx_h))
        hfd_freq[rn] = np.array(fl)

    # ================================================================
    # Trend statistics
    # ================================================================
    m_s = np.isfinite(sah_east)
    sl_s, ic_s, r_s, p_s, _ = stats.linregress(years[m_s], sah_east[m_s])
    m_w = np.isfinite(wnp_west)
    sl_w, ic_w, r_w, p_w, _ = stats.linregress(years[m_w], wnp_west[m_w])
    m_sn = np.isfinite(sah_north)
    sl_n, ic_n, r_n, p_n, _ = stats.linregress(years[m_sn], sah_north[m_sn])
    m_voe = np.isfinite(voe_ann)
    sl_v, ic_v, r_v, p_v, _ = stats.linregress(years[m_voe], voe_ann[m_voe])
    sl_vf, ic_vf, r_vf, p_vf, _ = stats.linregress(years, von_freq_ann)


    # ================================================================
    # Compute EAJ / WPJ latitude and strength
    # ================================================================
    print("Computing jet metrics...", flush=True)
    eaj_lat_ann, eaj_str_ann = [], []
    eaji_ann_list = []
    wpj_lat_ann, wpj_str_ann = [], []
    for y in years:
        d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
        u200 = d.u.sel(level=200, latitude=slice(60, 5),
                       time=slice(f"{y}-07-01", f"{y}-08-31")).load().mean("time")
        u200 = u200.assign_coords(longitude=((u200.longitude + 180) % 360) - 180).sortby("longitude")
        d.close()
        u_lats = u200.latitude.values; u_lons = u200.longitude.values
        for jet_lon, lat_list, str_list in [((80,130), eaj_lat_ann, eaj_str_ann),
                                             ((130,170), wpj_lat_ann, wpj_str_ann)]:
            lon_j = (u_lons >= jet_lon[0]) & (u_lons <= jet_lon[1])
            lat_j = (u_lats >= 25) & (u_lats <= 55)
            u_sub = u200.values[np.ix_(lat_j, lon_j)]
            u_zonal = u_sub.mean(axis=1)
            lat_list.append(float(u_lats[lat_j][np.argmax(u_zonal)]))
            u_f64 = u_sub.astype(np.float64)
            str_list.append(float(np.nanmean(u_f64)) if not np.isnan(u_f64).all() else np.nan)
    eaj_lat_ann = np.array(eaj_lat_ann); eaj_str_ann = np.array(eaj_str_ann)
    # Compute EAJI using common function
    eaji_ann = np.array([compute_eaji(y, DAILY, U_DIR) for y in years])
    wpj_lat_ann = np.array(wpj_lat_ann); wpj_str_ann = np.array(wpj_str_ann)
    # Trends
    sl_el, _, r_el, p_el, _ = stats.linregress(years, eaj_lat_ann)
    sl_wl, _, r_wl, p_wl, _ = stats.linregress(years, wpj_lat_ann)
    m_ws = np.isfinite(wpj_str_ann)
    sl_wstr, _, r_wstr, p_wstr, _ = stats.linregress(years[m_ws], wpj_str_ann[m_ws])

    # ================================================================
    # PLOT: 4x2
    # ================================================================
    print("Plotting...", flush=True)
    fig, axes = plt.subplots(4, 2, figsize=(18, 22))
    fig.subplots_adjust(left=0.08, right=0.92, top=0.96, bottom=0.05,
                        hspace=0.38, wspace=0.30)
    XL = (YEAR0 - 1, YEAR1 + 1)

    # ------------------------------------------------------------------
    # (a) SAH east + WNPSH west boundary convergence
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    sm_sah = smooth5(sah_east, years)
    sm_wnp = smooth5(wnp_west, years)

    # Fill between the two boundaries (gap = light gray, overlap = orange)
    for i in range(len(years) - 1):
        y_lo = min(sah_east[i], wnp_west[i])
        y_hi = max(sah_east[i], wnp_west[i])
        col = "#E65100" if sah_east[i] > wnp_west[i] else "#BBDEFB"
        al = 0.25 if sah_east[i] > wnp_west[i] else 0.12
        ax.fill_between([years[i], years[i+1]],
                        [sah_east[i], sah_east[i+1]],
                        [wnp_west[i], wnp_west[i+1]],
                        color=col, alpha=al, zorder=1, linewidth=0)

    ax.plot(sm_sah.index, sm_sah.values, color="#1A237E", lw=3.0, zorder=4,
            label="SAH east boundary")
    ax.plot(years, sl_s * years + ic_s, color="#1A237E", lw=1.3, ls="--",
            alpha=0.7, zorder=2)
    ax.plot(sm_wnp.index, sm_wnp.values, color="#B71C1C", lw=3.0, zorder=4,
            label="WNPSH west boundary")
    ax.plot(years, sl_w * years + ic_w, color="#B71C1C", lw=1.3, ls="--",
            alpha=0.7, zorder=2)

    # Scatter (subtle)
    ax.scatter(years, sah_east, color="#1A237E", s=16, alpha=0.3, zorder=3,
               linewidths=0)
    ax.scatter(years, wnp_west, color="#B71C1C", s=16, alpha=0.3, zorder=3,
               linewidths=0)

    # Trend text - top-right, compact
    txt = ("SAH east:   %+.1f\u00b0/dec%s\n"
           "WNPSH west: %+.1f\u00b0/dec%s"
           % (sl_s * 10, sig_str(p_s), sl_w * 10, sig_str(p_w)))
    ax.text(0.97, 0.97, txt, transform=ax.transAxes, fontsize=12,
            va="top", ha="right", family="monospace",
            bbox=dict(facecolor="white", edgecolor="#ccc", alpha=0.9,
                      boxstyle="round,pad=0.3"))

    ax.legend(loc="lower left", frameon=True, fancybox=False,
              edgecolor="#ccc", fontsize=11, ncol=1)
    ax.set_ylabel(u"Longitude (\u00b0E)")
    ax.set_title(u"(a) SAH \u2013 WNPSH boundary convergence (30\u201340\u00b0N, JA)",
                 loc="left", fontweight="bold", pad=5)
    ax.set_xlim(*XL)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # ------------------------------------------------------------------
    # (b) SAH northernmost latitude in 115-145E (ylim from 20)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    colors_b = np.where(sah_north >= 33, "#1A237E", "#90CAF9")
    ax.bar(years, sah_north, color=colors_b, alpha=0.7, width=0.8,
           edgecolor="none")
    sm_n = smooth5(sah_north, years)
    ax.plot(sm_n.index, sm_n.values, color="k", lw=2.5)
    ax.plot(years, sl_n * years + ic_n, color=C_TREND, lw=1.5, ls="--")
    ax.axhline(33, color="#E65100", lw=1.8, ls=":", alpha=0.8)
    ax.text(YEAR1 + 0.3, 33, u"33\u00b0N", color="#E65100", fontsize=11,
            va="center", ha="left", fontweight="bold")
    ax.text(0.97, 0.97,
            "%+.2f\u00b0N/dec%s" % (sl_n * 10, sig_str(p_n)),
            transform=ax.transAxes, fontsize=13, va="top", ha="right",
            fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="#ccc", alpha=0.9,
                      boxstyle="round,pad=0.3"))
    ax.set_ylabel(u"Latitude (\u00b0N)")
    ax.set_title(u"(b) SAH northernmost extent (115\u2013145\u00b0E)",
                 loc="left", fontweight="bold", pad=5)
    ax.set_xlim(*XL)
    ax.set_ylim(20, None)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # ------------------------------------------------------------------
    # (c) VOE = SAH_east - WNPSH_west: gap vs overlap regime
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    # Positive = overlap (orange/red), negative = gap (blue)
    col_voe = np.where(voe_ann >= 0, "#E65100", "#1565C0")
    ax.bar(years, voe_ann, color=col_voe, alpha=0.7, width=0.8, edgecolor="none")
    sm_v = smooth5(voe_ann, years)
    ax.plot(sm_v.index, sm_v.values, color="k", lw=2.5, zorder=5)
    ax.plot(years, sl_v * years + ic_v, color=C_TREND, lw=1.5, ls="--")
    ax.axhline(0, color="k", lw=1.2, zorder=4)

    # Regime labels
    ax.text(0.02, 0.03, u"SAH east < WNPSH west (gap)",
            transform=ax.transAxes, fontsize=11, color="#1565C0",
            fontweight="bold", va="bottom")
    ax.text(0.02, 0.97, u"SAH east > WNPSH west (overlap)",
            transform=ax.transAxes, fontsize=11, color="#E65100",
            fontweight="bold", va="top")

    ax.text(0.97, 0.50,
            "%+.1f\u00b0/dec%s" % (sl_v * 10, sig_str(p_v)),
            transform=ax.transAxes, fontsize=13, va="center", ha="right",
            fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="#ccc", alpha=0.9,
                      boxstyle="round,pad=0.3"))
    ax.set_ylabel(u"SAH east \u2212 WNPSH west (\u00b0lon)")
    ax.set_title("(c) Vertical overlap extent (VOE)",
                 loc="left", fontweight="bold", pad=5)
    ax.set_xlim(*XL)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # ------------------------------------------------------------------
    # (d) EAJI time series + trend
    ax = axes[1, 1]
    eaji_z = (eaji_ann - eaji_ann.mean()) / eaji_ann.std(ddof=1)
    colors_ea = ["#2E7D32" if v>0 else "#1565C0" for v in eaji_ann]
    ax.bar(years, eaji_z, color=colors_ea, alpha=0.7, edgecolor="#333", lw=0.3)
    rm_ea = pd.Series(eaji_z).rolling(11, center=True).mean().values
    ax.plot(years, rm_ea, color="k", lw=2.5)
    sl_ea,ic_ea,_,p_ea,_=stats.linregress(years[np.isfinite(eaji_ann)],eaji_ann[np.isfinite(eaji_ann)])
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xlim(YEAR0-1, years[-1]+1); ax.set_xlabel("Year")
    ax.set_ylabel("EAJI (standardized)")
    star_ea = "***" if p_ea<0.001 else "**" if p_ea<0.01 else "*" if p_ea<0.05 else ""
    ax.set_title(f"(d) EAJI trend: {sl_ea*10:+.2f}/dec{star_ea}",
                 loc="left", fontweight="bold", pad=4)
    despine(ax)
    # (e) VOE vs SE China HFD — normalized overlay with shaded envelope
    # ------------------------------------------------------------------
    ax = axes[2, 0]
    # Normalize
    voe_z = (voe_ann - np.nanmean(voe_ann)) / np.nanstd(voe_ann, ddof=1)
    hfd_se_z = (hfd_freq["SE China"] - np.mean(hfd_freq["SE China"])) / np.std(hfd_freq["SE China"], ddof=1)
    sm_voe_z = smooth5(voe_z, years)
    sm_hfd_se_z = smooth5(hfd_se_z, years)

    # Bars for VOE
    ax.bar(years - 0.2, voe_z, width=0.4, color=C_SE, alpha=0.35,
           edgecolor="none", label="VOE")
    # Bars for HFD
    ax.bar(years + 0.2, hfd_se_z, width=0.4, color="#FF8F00", alpha=0.35,
           edgecolor="none", label="SE China HFD")
    # Smoothed lines
    ax.plot(sm_voe_z.index, sm_voe_z.values, color=C_SE, lw=3.0, zorder=5)
    ax.plot(sm_hfd_se_z.index, sm_hfd_se_z.values, color="#FF8F00", lw=3.0,
            ls="--", zorder=5)
    ax.axhline(0, color="#888", lw=0.8)

    r_vh, p_vh = stats.pearsonr(voe_ann[m_voe], hfd_freq["SE China"][m_voe])
    ax.text(0.97, 0.97,
            "r = %+.2f%s" % (r_vh, sig_str(p_vh)),
            transform=ax.transAxes, fontsize=15, va="top", ha="right",
            fontweight="bold", color=C_SE,
            bbox=dict(facecolor="white", edgecolor="#ccc", alpha=0.9,
                      boxstyle="round,pad=0.3"))
    ax.legend(loc="upper left", frameon=True, fancybox=False,
              edgecolor="#ccc", fontsize=11, ncol=2)
    ax.set_ylabel("Standardized anomaly")
    ax.set_title("(e) VOE vs SE China HFD frequency",
                 loc="left", fontweight="bold", pad=5)
    ax.set_xlim(*XL)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # ------------------------------------------------------------------
    # (f) EAJI vs Korea+Japan HFD — normalized overlay
    ax = axes[2, 1]
    eaji_std2 = (eaji_ann - eaji_ann.mean()) / eaji_ann.std(ddof=1)
    hfd_kr = hfd_freq["Korea"] + hfd_freq["Japan"]
    hfd_kr_std = (hfd_kr - hfd_kr.mean()) / hfd_kr.std(ddof=1)
    ax.bar(years, eaji_std2, 0.8, color="#2E7D32", alpha=0.5, edgecolor="none", label="EAJI")
    ax.plot(years, hfd_kr_std, color="#333", lw=2, label="Korea+Japan HFD")
    m_valid = np.isfinite(eaji_ann) & np.isfinite(hfd_kr)
    r_ef, p_ef = stats.pearsonr(eaji_ann[m_valid], hfd_kr[m_valid])
    ax.text(0.98, 0.96, f"r = {r_ef:+.2f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=18, fontweight="bold", color="#2E7D32")
    ax.set_xlim(YEAR0-1, years[-1]+1); ax.set_xlabel("Year")
    ax.set_ylabel("Standardized anomaly")
    ax.set_title("(f) EAJI vs Korea+Japan HFD frequency",
                 loc="left", fontweight="bold", pad=4)
    ax.legend(frameon=False, fontsize=14, loc="upper left")
    despine(ax)
    # (g) EAJ latitude trend
    # ------------------------------------------------------------------
    ax = axes[3, 0]
    ax.bar(years, eaj_lat_ann - eaj_lat_ann.mean(),
           color=np.where(eaj_lat_ann > eaj_lat_ann.mean(), "#B22222", "#1565C0"),
           alpha=0.7, edgecolor="#333", lw=0.5)
    rm_el = pd.Series(eaj_lat_ann).rolling(11, center=True).mean().values
    ax.plot(years, rm_el - eaj_lat_ann.mean(), color="#333", lw=2.5, label="11-yr running mean")
    ax.plot(years, sl_el * years + (eaj_lat_ann.mean() - sl_el * years.mean()) - eaj_lat_ann.mean(),
            color="#B22222", lw=2, ls="--",
            label=f"trend: {sl_el:+.03f}°/yr {'*' if p_el<0.05 else 'n.s.'} (p={p_el:.3f})")
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xlim(XL); ax.set_xlabel("Year")
    ax.set_ylabel(f"EAJ latitude anomaly (°N)\n(mean={eaj_lat_ann.mean():.1f}°N)")
    ax.set_title("(g) EAJ latitude (80-130°E): northward trend", loc="left", fontweight="bold")
    ax.legend(frameon=True, fontsize=11); despine(ax)

    # ------------------------------------------------------------------
    # (h) WPJ latitude + strength trend
    # ------------------------------------------------------------------
    ax = axes[3, 1]
    ax.bar(years, wpj_lat_ann - wpj_lat_ann.mean(),
           color=np.where(wpj_lat_ann > wpj_lat_ann.mean(), "#B22222", "#1565C0"),
           alpha=0.7, edgecolor="#333", lw=0.5)
    rm_wl = pd.Series(wpj_lat_ann).rolling(11, center=True).mean().values
    ax.plot(years, rm_wl - wpj_lat_ann.mean(), color="#333", lw=2.5, label="11-yr running mean")
    ax.plot(years, sl_wl * years + (wpj_lat_ann.mean() - sl_wl * years.mean()) - wpj_lat_ann.mean(),
            color="#B22222", lw=2, ls="--",
            label=f"lat trend: {sl_wl:+.03f}°/yr (p={p_wl:.3f})")
    ax.axhline(0, color="#999", lw=0.8)
    # Add strength on twin axis
    ax2 = ax.twinx()
    wpj_str_z = (wpj_str_ann - np.nanmean(wpj_str_ann)) / np.nanstd(wpj_str_ann, ddof=1)
    ax2.plot(years, wpj_str_ann, color="#E07A18", lw=2, alpha=0.7,
             label=f"WPJ strength: {sl_wstr:+.03f} m/s/yr {'**' if p_wstr<0.01 else '*' if p_wstr<0.05 else ''}")
    m_ws2 = np.isfinite(wpj_str_ann)
    ax2.plot(years[m_ws2], sl_wstr * years[m_ws2] + (np.nanmean(wpj_str_ann) - sl_wstr * years[m_ws2].mean()),
             color="#E07A18", lw=2, ls="--", alpha=0.7)
    ax2.set_ylabel("WPJ strength (m/s)", color="#E07A18")
    ax2.tick_params(axis="y", labelcolor="#E07A18")
    ax.set_xlim(XL); ax.set_xlabel("Year")
    ax.set_ylabel(f"WPJ latitude anomaly (°N)\n(mean={wpj_lat_ann.mean():.1f}°N)")
    ax.set_title("(h) WPJ latitude (130-170°E) + strength trend", loc="left", fontweight="bold")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=True, fontsize=10, loc="lower left")
    despine(ax)

    # ---- Save ----
    import glob
    for old in glob.glob(f"{QUALITY_OUT}/Fig8_VOE_VON_Trends.*"):
        os.remove(old)
        print(f"Deleted old: {old}")

    for ext in ["png", "pdf"]:
        p = f"{QUALITY_OUT}/Fig8_VOE_VON_Trends.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04,
                    facecolor="white")
        print(f"Saved: {p}")
    plt.close(fig)

    print("\n=== Summary ===")
    print(f"SAH east trend: {sl_s*10:+.1f} deg/dec (r={r_s:.3f}, p={p_s:.6f})")
    print(f"WNPSH west trend: {sl_w*10:+.1f} deg/dec (r={r_w:.3f}, p={p_w:.6f})")
    print(f"SAH north trend: {sl_n*10:+.2f} deg/dec (r={r_n:.3f}, p={p_n:.6f})")
    print(f"VOE trend: {sl_v*10:+.1f} deg/dec (r={r_v:.3f}, p={p_v:.6f})")
    print(f"EAJ lat trend: {sl_el*10:+.2f} deg/dec (r={r_el:.3f}, p={p_el:.6f})")
    print(f"WPJ lat trend: {sl_wl*10:+.2f} deg/dec (r={r_wl:.3f}, p={p_wl:.6f})")
    print(f"WPJ str trend: {sl_wstr*10:+.2f} m/s/dec (r={r_wstr:.3f}, p={p_wstr:.6f})")
    print(f"VON freq trend: {sl_vf*10:+.1f}/dec (r={r_vf:.3f}, p={p_vf:.6f})")
    print(f"VOE vs SE China HFD: r={r_vh:.3f}, p={p_vh:.6f}")
    # VON removed, now using EAJI


if __name__ == "__main__":
    main()
