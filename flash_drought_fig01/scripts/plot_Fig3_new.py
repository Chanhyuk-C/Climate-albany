#!/usr/bin/env python3
"""New Figure 3 (JA 1982-2025): EAJI mechanism + VOE/VON HFD impact.
(a) EAJI U200 jet centerline map (each year, colored by time)
(b) SAH-WNPSH overlap: EAJI jet-north vs jet-south years
(c) VOE tercile -> SE China short/long HFD boxplot
(d) VON tercile -> Korea/Japan total HFD boxplot
"""
import os, sys, glob, warnings
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
warnings.filterwarnings("ignore")

sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import (apply_style, PROJ, C_SE, C_KR, C_JP,
                               sig_label, despine)

# ── constants ─────────────────────────────────────────────────────────────────
G = 9.80665
YEAR0, YEAR1 = 1982, 2025
BASE  = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
DAILY_GPH = "/data1/ERA5/pressure_level/daily_1.0/geopotential"
DAILY_U   = "/data1/ERA5/pressure_level/daily_1.0/u_component_of_wind"
HFD_FILE  = (BASE + "/003.Heatwave_Prcp/000.data/02.For_Satellite/"
             "ERA5-land_RZ_pentad_Flash_drought_19802025.nc")
OUTD = (BASE + "/004.Teleconnection/figure01/EastAsia/"
        "true_vertical_overlap/FINAL_QUALITY")
SAH_TH, WNP_TH = 12520, 5880
years = np.arange(YEAR0, YEAR1 + 1)
nt = len(years)

HFD_R = {
    "SE China": {"lat": slice(22, 32), "lon": slice(105, 122)},
    "Korea":    {"lat": slice(33, 38), "lon": slice(125, 130)},
    "Japan":    {"lat": slice(30, 40), "lon": slice(130, 142)},
}

# ── helpers ───────────────────────────────────────────────────────────────────
def roll_lon(da):
    return (da.assign_coords(longitude=((da.longitude + 180) % 360) - 180)
              .sortby("longitude").sel(longitude=slice(-40, 180)))


def detrend(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3:
        return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)


def wt_frac(mask, lats):
    w = np.cos(np.deg2rad(lats))
    return float(np.sum(mask * w[:, None]) /
                 np.sum(w[:, None] * np.ones_like(mask))) * 100


def event_lengths(act_1d):
    d = np.diff(np.r_[False, act_1d, False].astype(int))
    return np.where(d == -1)[0] - np.where(d == 1)[0]


def load_z_ja(year):
    """Load Z200/Z500 JA. Use combined prior for <=2023, daily files for 2024+."""
    if year <= 2023:
        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        z = (ds["z"].sel(level=[200, 500], latitude=slice(60, 10),
                         time=slice(f"{year}-07-01", f"{year}-08-31")) / G).load()
        ds.close()
    else:
        fz = sorted(glob.glob(f"{DAILY_GPH}/ERA5d_{year}07*.nc") +
                    glob.glob(f"{DAILY_GPH}/ERA5d_{year}08*.nc"))
        ds = xr.open_mfdataset(fz, combine="by_coords")
        z = (ds["z"].sel(level=[200, 500], latitude=slice(60, 10)) / G).load()
        ds.close()
    return roll_lon(z)


def load_u200_ja(year):
    """Load U200 JA. Use combined prior for <=2023, daily u files for 2024+."""
    if year <= 2023:
        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        if "u" not in ds.data_vars:
            ds.close()
            return None
        u = ds["u"].sel(level=200, latitude=slice(60, 10),
                        time=slice(f"{year}-07-01", f"{year}-08-31")).load()
        ds.close()
    else:
        fu = sorted(glob.glob(f"{DAILY_U}/ERA5d_{year}07*.nc") +
                    glob.glob(f"{DAILY_U}/ERA5d_{year}08*.nc"))
        if not fu:
            return None
        ds = xr.open_mfdataset(fu, combine="by_coords")
        u = ds["u"].sel(level=200, latitude=slice(60, 10)).load()
        ds.close()
    return roll_lon(u)


def compute_eaji(u2d, lats, lons):
    """EAJI = mean U200(40-50N, 100-150E) - mean U200(30-40N, 100-150E)."""
    lon_m = (lons >= 100) & (lons <= 150)
    n_m = (lats >= 40) & (lats <= 50)
    s_m = (lats >= 30) & (lats <= 40)
    wn = np.cos(np.deg2rad(lats[n_m]))
    ws = np.cos(np.deg2rad(lats[s_m]))
    un = u2d[n_m][:, lon_m].mean(axis=1)
    us = u2d[s_m][:, lon_m].mean(axis=1)
    if np.isnan(un).all():
        return np.nan
    return float(np.average(un, weights=wn) - np.average(us, weights=ws))


def jet_centerline(u2d, lats, lons, threshold=20.0, lat_range=(30, 55)):
    """Midpoint latitude of U200 >= threshold belt at each longitude."""
    lm = (lats >= lat_range[0]) & (lats <= lat_range[1])
    lat_s = np.sort(lats[lm])
    u_s = u2d[lm][np.argsort(lats[lm])]
    centers = np.full(len(lons), np.nan)
    for j in range(len(lons)):
        y = u_s[:, j] - threshold
        good = np.isfinite(y)
        if good.sum() < 3:
            continue
        yy, ll = y[good], lat_s[good]
        crossings = []
        for k in range(len(yy) - 1):
            if yy[k] == 0:
                crossings.append(ll[k])
            elif yy[k] * yy[k + 1] < 0:
                f = -yy[k] / (yy[k + 1] - yy[k])
                crossings.append(ll[k] + f * (ll[k + 1] - ll[k]))
        if len(crossings) >= 2:
            centers[j] = 0.5 * (min(crossings) + max(crossings))
        elif len(crossings) == 1 and np.nanmax(yy) >= 0:
            centers[j] = 0.5 * (crossings[0] + ll[np.nanargmax(yy)])
    valid = np.isfinite(centers)
    if valid.sum() >= 5:
        centers = pd.Series(centers).rolling(5, center=True, min_periods=2).mean().values
    return centers


def setup_map(ax, ext=(80, 160, 12, 55)):
    ax.set_extent(ext, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F5F4F0", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#f0f4f8", zorder=0)
    ax.coastlines("50m", lw=0.6, color="k", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.3, edgecolor="k", zorder=5)
    ax.set_xticks(np.arange(80, 165, 20), crs=PROJ)
    ax.set_yticks([15, 25, 35, 45, 55], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=13, length=3, width=0.7)


def boxplot_pair(ax, vals_lo, vals_hi, x_pos, color, label_lo="", label_hi=""):
    """Draw a low/high paired boxplot at x_pos, x_pos+0.75."""
    kw = dict(showfliers=False,
              medianprops=dict(color="k", lw=1.2),
              whiskerprops=dict(color="#333", lw=0.8),
              capprops=dict(color="#333", lw=0.8))
    for vals, xp, alpha in [(vals_lo, x_pos, 0.28), (vals_hi, x_pos + 0.75, 0.82)]:
        bp = ax.boxplot([vals], positions=[xp], widths=0.58,
                        patch_artist=True, **kw)
        bp["boxes"][0].set(facecolor=color, alpha=alpha,
                           edgecolor=color, lw=0.9)
    _, pv = mannwhitneyu(vals_lo, vals_hi, alternative="two-sided")
    ym = max(np.nanmax(vals_lo), np.nanmax(vals_hi)) * 1.08
    ax.text(x_pos + 0.375, ym, sig_label(pv),
            ha="center", va="bottom", fontsize=13, fontweight="bold")


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    apply_style()
    plt.rcParams.update({
        "font.size": 14, "axes.labelsize": 14, "axes.titlesize": 15,
        "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
    })

    # ── 1. Load Z200/Z500 + U200 for all years ───────────────────────────────
    print("Loading Z200/Z500/U200...", flush=True)
    eaji_arr  = np.full(nt, np.nan)
    u200_all  = []
    z200_all  = []
    z500_all  = []
    ov_freq_all = []
    voe_ann   = np.full(nt, np.nan)
    von_ann   = np.full(nt, np.nan)
    ld_out = lo_out = None

    for i, year in enumerate(years):
        print(f"  {year}", end="\r", flush=True)
        z = load_z_ja(year)
        u = load_u200_ja(year)
        ld = z.latitude.values; lo = z.longitude.values
        if ld_out is None:
            ld_out = ld; lo_out = lo
        td = pd.to_datetime(z.time.values)

        z2m = z.sel(level=200).mean("time").values
        z5m = z.sel(level=500).mean("time").values
        z200_all.append(z2m); z500_all.append(z5m)

        if u is not None:
            u2m = u.mean("time").values
            u200_all.append(u2m)
            eaji_arr[i] = compute_eaji(u2m, ld, lo)
        else:
            u200_all.append(np.full_like(z2m, np.nan))

        # Pentad VOE/VON + overlap frequency
        yr_voe, yr_von = [], []
        ov_sum = np.zeros_like(z2m); ov_cnt = 0
        ps = pd.Timestamp(f"{year}-07-01")
        while ps <= pd.Timestamp(f"{year}-08-26"):
            pe = ps + pd.Timedelta(days=4)
            m = (td >= ps) & (td <= pe)
            if m.sum() == 0:
                ps += pd.Timedelta(days=5); continue
            p = z.isel(time=m).mean("time")
            z2p = p.sel(level=200).values; z5p = p.sel(level=500).values
            ov = (z2p >= SAH_TH) & (z5p >= WNP_TH)
            ov_sum += ov.astype(float); ov_cnt += 1
            ms = (ld >= 15) & (ld <= 33); ml = (lo >= 105) & (lo <= 145)
            yr_voe.append(wt_frac(ov[np.ix_(ms, ml)], ld[ms]))
            mn = (lo >= 115) & (lo <= 145)
            ov_n = ov[:, mn]
            if ov_n.any():
                ni = np.where(ov_n.any(axis=1))[0]
                yr_von.append(float(ld[ni[0]]))
            else:
                yr_von.append(np.nan)
            ps += pd.Timedelta(days=5)

        ov_freq_all.append(ov_sum / max(ov_cnt, 1) * 100)
        voe_ann[i] = np.nanmean(yr_voe) if yr_voe else np.nan
        valid_v = [v for v in yr_von if np.isfinite(v)]
        von_ann[i] = np.nanmean(yr_von) if valid_v else np.nan

    print()
    z200_all   = np.array(z200_all)
    z500_all   = np.array(z500_all)
    u200_all   = np.array(u200_all)
    ov_freq_all = np.array(ov_freq_all)

    # ── 2. EAJI quartile masks ────────────────────────────────────────────────
    n_q = nt // 4
    valid_eaji = np.isfinite(eaji_arr)
    rank = np.full(nt, -1)
    rank[valid_eaji] = np.argsort(np.argsort(eaji_arr[valid_eaji]))
    nvalid = valid_eaji.sum()
    jet_lo = np.where(valid_eaji & (rank < n_q))[0]
    jet_hi = np.where(valid_eaji & (rank >= nvalid - n_q))[0]

    # ── 3. HFD metrics ────────────────────────────────────────────────────────
    print("Loading HFD...", flush=True)
    ds = xr.open_dataset(HFD_FILE)
    hfd = ds["HFD"].sel(time=slice(str(YEAR0), str(YEAR1))).load()
    ds.close()
    times = pd.to_datetime(hfd.time.values)
    ja = (times.month >= 7) & (times.month <= 8)
    hfd_ja = hfd.isel(time=ja); ja_t = times[ja]

    hfd_short, hfd_long, hfd_total = {}, {}, {}
    for rn, bx in HFD_R.items():
        h = hfd_ja.sel(**bx)
        ny_h, nx_h = len(h.lat), len(h.lon)
        sl_yr, ll_yr, tl_yr = [], [], []
        for yr in years:
            arr = h.isel(time=ja_t.year == yr).values
            act = arr > 0.5
            st = lt = tt = 0
            for j in range(ny_h):
                for ii in range(nx_h):
                    lens = event_lengths(act[:, j, ii])
                    st += int(np.sum(lens <= 3))
                    lt += int(np.sum(lens >= 4))
                    tt += len(lens)
            g = ny_h * nx_h
            sl_yr.append(st / g); ll_yr.append(lt / g); tl_yr.append(tt / g)
        hfd_short[rn] = np.array(sl_yr)
        hfd_long[rn]  = np.array(ll_yr)
        hfd_total[rn] = np.array(tl_yr)

    # ── 4. VOE / VON tercile masks ────────────────────────────────────────────
    voe_q33 = np.nanpercentile(voe_ann, 33)
    voe_q67 = np.nanpercentile(voe_ann, 67)
    voe_lo  = voe_ann <= voe_q33
    voe_hi  = voe_ann >= voe_q67

    m_von   = np.isfinite(von_ann)
    von_q33 = np.nanpercentile(von_ann[m_von], 33)
    von_q67 = np.nanpercentile(von_ann[m_von], 67)
    von_lo  = (von_ann <= von_q33) & m_von
    von_hi  = (von_ann >= von_q67) & m_von

    # ── 5. Plot ───────────────────────────────────────────────────────────────
    print("Plotting...", flush=True)
    fig = plt.figure(figsize=(17.0, 14.0))
    gs = fig.add_gridspec(2, 2,
                          left=0.07, right=0.975, top=0.955, bottom=0.06,
                          hspace=0.42, wspace=0.22,
                          height_ratios=[1.25, 0.75])

    cmap_yr = mcolors.LinearSegmentedColormap.from_list(
        "jet_yr",
        ["#2166AC", "#67A9CF", "#D1E5F0", "#FFFFFF", "#FDDBC7", "#EF8A62", "#B2182B"])
    norm_yr = mcolors.TwoSlopeNorm(vmin=YEAR0, vcenter=int((YEAR0 + YEAR1) / 2), vmax=YEAR1)

    # ── (a) EAJI jet centerline map ───────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0], projection=PROJ)
    setup_map(ax)

    jet_all = []
    for i in range(nt):
        jc = jet_centerline(u200_all[i], ld_out, lo_out)
        jet_all.append(jc)
    jet_all = np.array(jet_all, dtype=float)

    # 5-yr running mean per longitude
    jet_sm = np.full_like(jet_all, np.nan)
    for j in range(jet_all.shape[1]):
        jet_sm[:, j] = (pd.Series(jet_all[:, j])
                          .rolling(5, center=True, min_periods=3).mean().values)

    for i, yr in enumerate(years):
        if np.isnan(jet_sm[i]).all():
            continue
        ax.plot(lo_out, jet_sm[i], color=cmap_yr(norm_yr(yr)),
                lw=1.3, alpha=0.88, transform=PROJ, zorder=5)

    # climatological centerline
    u_clim = np.nanmean(u200_all, axis=0)
    jc_clim = jet_centerline(u_clim, ld_out, lo_out)
    ax.plot(lo_out, jc_clim, color="k", lw=3.2, transform=PROJ, zorder=9)

    ax.plot([80, 160], [33, 33], color="#555", lw=1.0, ls="--",
            transform=PROJ, zorder=8)

    # EAJI boxes
    for lat_b, ls_ in [((40, 50), "-"), ((30, 40), "--")]:
        ax.add_patch(Rectangle((100, lat_b[0]), 50, lat_b[1] - lat_b[0],
                                lw=2.2, edgecolor="#2E7D32", facecolor="none",
                                ls=ls_, transform=PROJ, zorder=10))

    ax.legend([Line2D([], [], color="k", lw=3.2),
               Line2D([], [], color=cmap_yr(norm_yr(YEAR0)), lw=1.5),
               Line2D([], [], color=cmap_yr(norm_yr(YEAR1)), lw=1.5)],
              ["Clim.", str(YEAR0), str(YEAR1)],
              loc="lower left", fontsize=12, frameon=True,
              framealpha=0.92, edgecolor="#bbb", handlelength=2.0)
    ax.set_title("(a) EAJI U200 jet centerline (5-yr running mean)",
                 loc="left", fontweight="bold", pad=4)

    sm_yr = plt.cm.ScalarMappable(cmap=cmap_yr, norm=norm_yr)
    sm_yr.set_array([])
    pos_a = gs[0, 0].get_position(fig)
    cax_a = fig.add_axes([pos_a.x0 + 0.18 * pos_a.width,
                          pos_a.y0 - 0.032,
                          0.62 * pos_a.width, 0.013])
    cb_a = fig.colorbar(sm_yr, cax=cax_a, orientation="horizontal")
    cb_a.set_label("Year", fontsize=12, labelpad=1)
    cb_a.ax.tick_params(labelsize=11, length=3)
    cb_a.set_ticks(np.arange(1985, 2030, 10))
    cb_a.outline.set_linewidth(0.45)

    # ── (b) Overlap contours: jet north vs south ──────────────────────────────
    ax = fig.add_subplot(gs[0, 1], projection=PROJ)
    setup_map(ax)

    ov_hi = ov_freq_all[jet_hi].mean(0)   # jet north
    ov_lo = ov_freq_all[jet_lo].mean(0)   # jet south
    levs = [10, 20, 40]
    cs_hi = ax.contour(lo_out, ld_out, ov_hi, levels=levs,
                       colors=["#D32F2F"], linewidths=[1.4, 2.0, 2.6],
                       transform=PROJ, zorder=6)
    ax.clabel(cs_hi, levs, fontsize=13, fmt="%d%%")
    cs_lo = ax.contour(lo_out, ld_out, ov_lo, levels=levs,
                       colors=["k"], linewidths=[1.4, 2.0, 2.6],
                       transform=PROJ, zorder=6)
    ax.clabel(cs_lo, levs, fontsize=13, fmt="%d%%")

    ax.plot([80, 160], [33, 33], color="#555", lw=1.0, ls="--",
            transform=PROJ, zorder=8)

    ax.legend([Line2D([], [], color="#D32F2F", lw=2.2),
               Line2D([], [], color="k", lw=2.2)],
              [f"Jet north (top {n_q} yrs)",
               f"Jet south (bot {n_q} yrs)"],
              loc="lower left", fontsize=12, frameon=True,
              framealpha=0.92, edgecolor="#bbb", handlelength=2.0)
    ax.set_title("(b) SAH–WNPSH overlap: EAJI jet north vs south",
                 loc="left", fontweight="bold", pad=4)

    # ── (c) VOE tercile → SE China short/long HFD ────────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    x0 = 0
    xticks, xlabels = [], []
    for metric, vals_dict, label in [
        ("Short", hfd_short, "Short (≤3 pent.)"),
        ("Long",  hfd_long,  "Long (≥4 pent.)"),
    ]:
        lo_v = vals_dict["SE China"][voe_lo]
        hi_v = vals_dict["SE China"][voe_hi]
        boxplot_pair(ax, lo_v, hi_v, x0, C_SE)
        xticks.append(x0 + 0.375)
        xlabels.append(label)
        x0 += 2.1

    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=12)
    ax.set_ylabel("HFD events grid⁻¹ yr⁻¹", labelpad=4)
    ax.set_title("(c) VOE tercile → SE China HFD", loc="left", fontweight="bold", pad=5)
    hs = [plt.Rectangle((0, 0), 1, 1, fc=C_SE, alpha=0.28, ec=C_SE, lw=0.9),
          plt.Rectangle((0, 0), 1, 1, fc=C_SE, alpha=0.82, ec=C_SE, lw=0.9)]
    ax.legend(hs, ["Low VOE (≤P33)", "High VOE (≥P67)"],
              frameon=False, fontsize=12, loc="upper left")
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # ── (d) VON tercile → Korea / Japan total HFD ────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    x0 = 0
    xticks, xlabels = [], []
    for rn, col in [("Korea", C_KR), ("Japan", C_JP)]:
        lo_v = hfd_total[rn][von_lo]
        hi_v = hfd_total[rn][von_hi]
        boxplot_pair(ax, lo_v, hi_v, x0, col)
        xticks.append(x0 + 0.375)
        xlabels.append(rn)
        x0 += 2.1

    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=13)
    ax.set_ylabel("HFD events grid⁻¹ yr⁻¹", labelpad=4)
    ax.set_title("(d) VON tercile → Korea/Japan total HFD", loc="left", fontweight="bold", pad=5)
    hs2 = [plt.Rectangle((0, 0), 1, 1, fc="#888", alpha=0.28, ec="#888", lw=0.9),
           plt.Rectangle((0, 0), 1, 1, fc="#888", alpha=0.82, ec="#888", lw=0.9)]
    ax.legend(hs2, ["Low VON (≤P33)", "High VON (≥P67)"],
              frameon=False, fontsize=12, loc="upper left")
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    fig.suptitle(
        "EAJI jet variability and VOE/VON impact on regional HFD (JA 1982–2025)",
        fontsize=16, fontweight="bold", y=0.985)

    for ext in ["png", "pdf"]:
        path = f"{OUTD}/Fig3_EAJI_VOE_VON.{ext}"
        fig.savefig(path, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
