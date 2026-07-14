#!/usr/bin/env python3
"""Fig3: SAH/WNPSH boundary evolution + ZE/ME separated rows.
Row 0: (a) SAH Z200 contour, (b) WNPSH Z500 contour + year colorbar
Row 1: (c) ZE timeseries (SAH east + WNPSH west + ZE index), (d) ZE → HFD bar
Row 2: (e) ME timeseries (SAH core + WNPSH core + ME index), (f) ME → HFD bar
"""
import os, sys, warnings, glob
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
warnings.filterwarnings("ignore")
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")
import numpy as np, pandas as pd, xarray as xr
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
import matplotlib.cm as cm
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpecFromSubplotSpec
from numpy.linalg import lstsq as ls
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import *

apply_style()
plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "axes.titlesize": 15,
                     "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14})

G = 9.80665; Y0, Y1 = 1982, 2025
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
U_DIR = "/data1/ERA5/pressure_level/daily_1.0/u_component_of_wind"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
DAILY_GPH = "/data1/ERA5/pressure_level/daily_1.0/geopotential"
HF = BASE + "/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1); nt = len(years)
EXT = [70, 165, 10, 55]

HFD_R = {"Mongolia":    {"lat": slice(38, 50), "lon": slice(80, 115)},
         "S. China":    {"lat": slice(20, 35), "lon": slice(95, 122)},
         "Korea-Japan": {"lat": slice(30, 40), "lon": slice(125, 142)}}

def roll_lon(da):
    return da.assign_coords(longitude=((da.longitude+180)%360)-180).sortby("longitude").sel(longitude=slice(-40,180))
def setup(ax):
    ax.set_extent(EXT, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F5F4F0")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#f0f4f8")
    ax.coastlines("50m", lw=.7, color="k", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=.35, edgecolor="k", zorder=5)
    ax.set_xticks(np.arange(75,165,15), crs=PROJ)
    ax.set_yticks([15,25,35,45], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=14, length=3, width=.6)
star = lambda p: "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else ""
def detrend_arr(yr, v):
    m=np.isfinite(v)
    if m.sum()<3: return v.copy()
    sl,ic,*_=stats.linregress(yr[m],v[m])
    out=v.copy(); out[m]=v[m]-(sl*yr[m]+ic); return out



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
    print("Loading data...", flush=True)
    z200_all, z500_all = [], []
    ze_ann, me_ann = [], []
    eaji_ann = []
    sah_east_ann, wnp_west_ann = [], []
    sah_core_ann, wnp_core_ann = [], []

    for year in years:
        if year <= 2023:
            ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
            sel = dict(latitude=slice(60,5), time=slice(f"{year}-07-01",f"{year}-08-31"))
            z200 = roll_lon((ds["z"].sel(level=200, **sel)/G).mean("time").load())
            z500 = roll_lon((ds["z"].sel(level=500, **sel)/G).mean("time").load())
            ds.close()
        else:
            flist = sorted(glob.glob(f"{DAILY_GPH}/ERA5d_{year}07*.nc") +
                           glob.glob(f"{DAILY_GPH}/ERA5d_{year}08*.nc"))
            ds = xr.open_mfdataset(flist, combine="by_coords")
            z_raw = ds["z"].sel(latitude=slice(60,5)).load()
            z_raw = z_raw.assign_coords(longitude=((z_raw.longitude+180)%360)-180
                                        ).sortby("longitude").sel(longitude=slice(-40,180))
            z200 = (z_raw.sel(level=200).mean("time")/G)
            z500 = (z_raw.sel(level=500).mean("time")/G)
            ds.close()

        ld = z200.latitude.values; lo = z200.longitude.values
        z2v = z200.values; z5v = z500.values
        z200_all.append(z2v); z500_all.append(z5v)

        # ZE
        lat_band = (ld>=25)&(ld<=35)
        sm = z2v[lat_band] >= 12480
        sah_east = lo[sm.any(axis=0)].max() if sm.any() else 70.0
        lon_e = lo >= 100
        wm = z5v[lat_band][:, lon_e] >= 5880
        if wm.any():
            wnp_west = lo[lon_e][wm.any(axis=0)].min()
        else:
            wnp_west = None
        sah_east_ann.append(sah_east)
        wnp_west_ann.append(wnp_west if wnp_west is not None else np.nan)
        ze_ann.append(sah_east - wnp_west if wnp_west is not None else sah_east - 180.0)

        # ME (full extent of each system)
        lat_m = (ld>=15)&(ld<=50)
        sah_lon = (lo>=30)&(lo<=140); wnp_lon = (lo>=100)&(lo<=180)
        sc = ld[lat_m][np.argmax(z2v[np.ix_(lat_m,sah_lon)].mean(axis=1))]
        wc = ld[lat_m][np.argmax(z5v[np.ix_(lat_m,wnp_lon)].mean(axis=1))]
        sah_core_ann.append(sc); wnp_core_ann.append(wc)
        me_ann.append((sc + wc) / 2)

        eaji_ann.append(compute_eaji(year, DAILY, U_DIR))
        print(f"  {year}", end=" ", flush=True)
    print()

    ze_ann = np.array(ze_ann); me_ann = np.array(me_ann)
    eaji_ann = np.array(eaji_ann)
    # Fill EAJI NaN with mean
    eaji_nan = np.isnan(eaji_ann)
    if eaji_nan.any(): eaji_ann[eaji_nan] = np.nanmean(eaji_ann)
    eaji_std = (eaji_ann-eaji_ann.mean())/eaji_ann.std(ddof=1)
    sah_east_ann = np.array(sah_east_ann); wnp_west_ann = np.array(wnp_west_ann)
    sah_core_ann = np.array(sah_core_ann); wnp_core_ann = np.array(wnp_core_ann)
    z200_all = np.array(z200_all); z500_all = np.array(z500_all)
    # Fill WNPSH NaN with climatology
    wnp_clim_west = np.nanmean(wnp_west_ann)
    wnp_west_ann[np.isnan(wnp_west_ann)] = wnp_clim_west

    # 5yr running mean for contours
    win = 5
    z200_rm = np.full_like(z200_all, np.nan); z500_rm = np.full_like(z500_all, np.nan)
    for j in range(z200_all.shape[1]):
        for k in range(z200_all.shape[2]):
            z200_rm[:,j,k] = pd.Series(z200_all[:,j,k]).rolling(win,center=True,min_periods=3).mean().values
            z500_rm[:,j,k] = pd.Series(z500_all[:,j,k]).rolling(win,center=True,min_periods=3).mean().values

    # HFD
    print("Loading HFD...", flush=True)
    ds = xr.open_dataset(HF); hfd = ds["HFD"].sel(time=slice(f"{Y0}",f"{Y1}")).load(); ds.close()
    times = pd.to_datetime(hfd.time.values); ja = (times.month>=7)&(times.month<=8)
    hfd_ja = hfd.isel(time=ja); ja_t = times[ja]
    hfd_dur = {}
    for rn, bx in HFD_R.items():
        h = hfd_ja.sel(lat=bx["lat"], lon=bx["lon"])
        hfd_dur[rn] = np.array([(h.isel(time=ja_t.year==yr).values>0.5).mean() for yr in years])

    ze_std = (ze_ann-np.nanmean(ze_ann))/np.nanstd(ze_ann,ddof=1)
    me_std = (me_ann-me_ann.mean())/me_ann.std(ddof=1)

    # Year colormap
    cmap_yr = mcolors.LinearSegmentedColormap.from_list(
        "yr_bwr", ["#2166AC","#4393C3","#92C5DE","#D1E5F0","#FFFFFF",
                    "#FDDBC7","#F4A582","#D6604D","#B2182B"])
    norm_yr = mcolors.TwoSlopeNorm(vmin=Y0, vcenter=2002, vmax=Y1)

    r_ze_me, _ = stats.pearsonr(ze_ann, me_ann)

    # ---- PLOT ----
    print("Plotting...", flush=True)
    fig = plt.figure(figsize=(16, 9.8))
    maps = fig.add_gridspec(
        1, 2, left=.06, right=.97, top=.965, bottom=.60, wspace=.14
    )
    bottom = fig.add_gridspec(
        1, 2, left=.06, right=.97, top=.45, bottom=.10, wspace=.14
    )

    # ===== Row 0: (a) SAH, (b) WNPSH contour maps =====
    ax_a = fig.add_subplot(maps[0, 0], projection=PROJ)
    setup(ax_a)
    for i in range(nt):
        if np.isnan(z200_rm[i]).all(): continue
        c = cmap_yr(norm_yr(years[i]))
        try: ax_a.contour(lo, ld, z200_rm[i], levels=[12480], colors=[c], linewidths=1.3, transform=PROJ, zorder=3+i*0.01)
        except: pass
    ax_a.contour(lo, ld, z200_all.mean(0), levels=[12480], colors=["k"], linewidths=3.0, transform=PROJ, zorder=8)
    ax_a.plot([70,165],[33,33], color="#333", lw=1, ls="--", transform=PROJ, zorder=7)
    ax_a.legend([Line2D([],[],color="k",lw=3), Line2D([],[],color=cmap_yr(0.0),lw=1.5),
                 Line2D([],[],color=cmap_yr(1.0),lw=2)],
                ["Climatology", str(Y0), str(Y1)],
                loc="upper right", fontsize=14, frameon=True, fancybox=True, framealpha=0.9, edgecolor="#ccc")
    ax_a.set_title("(a) SAH boundary (Z200 = 12480 gpm)", loc="left", fontweight="bold", pad=4)

    ax_b = fig.add_subplot(maps[0, 1], projection=PROJ)
    setup(ax_b)
    for i in range(nt):
        if np.isnan(z500_rm[i]).all(): continue
        c = cmap_yr(norm_yr(years[i]))
        try: ax_b.contour(lo, ld, z500_rm[i], levels=[5880], colors=[c], linewidths=1.3, transform=PROJ, zorder=3+i*0.01)
        except: pass
    ax_b.contour(lo, ld, z500_all.mean(0), levels=[5880], colors=["k"], linewidths=3.0, transform=PROJ, zorder=8)
    ax_b.plot([70,165],[33,33], color="#333", lw=1, ls="--", transform=PROJ, zorder=7)
    ax_b.legend([Line2D([],[],color="k",lw=3), Line2D([],[],color=cmap_yr(0.0),lw=1.5),
                 Line2D([],[],color=cmap_yr(1.0),lw=2)],
                ["Climatology", str(Y0), str(Y1)],
                loc="upper left", fontsize=14, frameon=True, fancybox=True, framealpha=0.9, edgecolor="#ccc")
    ax_b.set_title("(b) WNPSH boundary (Z500 = 5880 gpm)", loc="left", fontweight="bold", pad=4)

    # Thin colorbar attached to the first-row map axes.
    cax = fig.add_axes([.22, .545, .56, .018])
    sm_yr = cm.ScalarMappable(cmap=cmap_yr, norm=norm_yr); sm_yr.set_array([])
    cb = fig.colorbar(sm_yr, cax=cax, orientation="horizontal")
    cb.set_label("Year", fontsize=14, labelpad=2)
    cb.ax.tick_params(labelsize=14, length=3); cb.set_ticks(np.arange(1985, 2030, 5)); cb.outline.set_linewidth(.5)

    # ===== Row 1: (c) ZE timeseries, (d) ZE → HFD bar =====
    gs_ze = GridSpecFromSubplotSpec(2, 1, subplot_spec=bottom[0, 0], hspace=0.08, height_ratios=[1, 0.6])

    ax_ct = fig.add_subplot(gs_ze[0])
    ax_ct.plot(years, sah_east_ann, color="#D32F2F", lw=1.8, marker="o", ms=3.5, label="SAH east (Z200)", zorder=3)
    ax_ct.plot(years, wnp_west_ann, color="#1565C0", lw=1.8, marker="s", ms=3.5, label="WNPSH west (Z500)", zorder=3)
    for arr, col, nm in [(sah_east_ann,"#D32F2F","SAH"),(wnp_west_ann,"#1565C0","WNPSH")]:
        m=np.isfinite(arr)
        if m.sum()>3:
            sl,ic,_,p,_=stats.linregress(years[m],arr[m])
            ax_ct.plot(years, sl*years+ic, color=col, ls="--", lw=1.3, alpha=.5)
    ov_mask = np.isfinite(sah_east_ann) & np.isfinite(wnp_west_ann) & (sah_east_ann >= wnp_west_ann)
    ax_ct.fill_between(
        years, sah_east_ann, wnp_west_ann,
        where=ov_mask, interpolate=True,
        color="#F4A261", alpha=.42, linewidth=0, zorder=1,
        label="_nolegend_"
    )
    ax_ct.set_ylabel("Longitude (\u00b0E)"); ax_ct.set_xlim(Y0-1, Y1+1)
    y_lo = min(np.nanmin(wnp_west_ann), np.nanmin(sah_east_ann)) - 15
    y_hi = max(np.nanmax(wnp_west_ann), np.nanmax(sah_east_ann)) + 15
    ax_ct.set_ylim(y_hi, y_lo); ax_ct.set_xticklabels([])
    ax_ct.set_title("(c) Zonal Extent (ZE): SAH east \u2013 WNPSH west", loc="left", fontweight="bold", pad=4)
    ax_ct.legend(frameon=False, fontsize=14, loc="lower left", bbox_to_anchor=(0, -0.05), ncol=2)
    ax_ct.grid(axis="y", color="#D0D0D0", lw=.3, alpha=.5); despine(ax_ct)

    ax_cb = fig.add_subplot(gs_ze[1])
    ax_cb.plot(years, ze_ann, color="k", lw=1.8, label="ZE", zorder=2)
    ax_cb.scatter(years, ze_ann, color="k", s=25, edgecolors="white", lw=0.3, zorder=3)
    ax_cb.axhline(0, color="k", lw=.6)
    ax_cb.set_xlabel("Year"); ax_cb.set_ylabel("ZE (\u00b0)"); ax_cb.set_xlim(Y0-1, Y1+1)
    ax_cb.legend(frameon=False, fontsize=14, loc="upper left", bbox_to_anchor=(0, 1.1))
    ax_cb.grid(axis="y", color="#D0D0D0", lw=.3, alpha=.5); despine(ax_cb)

    # (d) ZE → HFD bar (raw + detrend)
    ax = fig.add_subplot(bottom[0, 1])
    ze_dt = detrend_arr(years, ze_ann)
    ze_dt_std = (ze_dt-np.nanmean(ze_dt))/np.nanstd(ze_dt,ddof=1)
    regions = list(HFD_R.keys()); x_pos = np.arange(len(regions)); w = 0.35
    ze_raw_r, ze_dt_r = [], []
    for rn in regions:
        h_raw = (hfd_dur[rn]-np.mean(hfd_dur[rn]))/np.std(hfd_dur[rn],ddof=1)
        h_dt = detrend_arr(years, hfd_dur[rn]); h_dt = (h_dt-np.mean(h_dt))/np.std(h_dt,ddof=1)
        m = np.isfinite(ze_std)
        r1,p1 = stats.pearsonr(ze_std[m],h_raw[m])
        r2,p2 = stats.pearsonr(ze_dt_std[m],h_dt[m])
        ze_raw_r.append((r1,p1)); ze_dt_r.append((r2,p2))
    ax.bar(x_pos-w/2, [r[0] for r in ze_raw_r], w, color="#C62828", alpha=.85, edgecolor="k", lw=.5, label="ZE")
    ax.bar(x_pos+w/2, [r[0] for r in ze_dt_r], w, color="#C62828", alpha=.40, edgecolor="#C62828", lw=1.0, hatch="//", label="ZE (det.)")
    for i in range(len(regions)):
        for val,pval,xoff in [(ze_raw_r[i][0],ze_raw_r[i][1],-w/2),(ze_dt_r[i][0],ze_dt_r[i][1],w/2)]:
            s=star(pval)
            if s: ax.text(x_pos[i]+xoff, val+0.02, s, ha="center", fontsize=14, fontweight="bold", color="k")
    ax.axhline(0, color="k", lw=.6)
    ax.set_xticks(x_pos); ax.set_xticklabels(regions, fontsize=14)
    ax.set_ylabel("r(ZE, HFD)"); ax.set_ylim(-0.3, 1.0)
    ax.set_title("(d) ZE \u2192 HFD frequency", loc="left", fontweight="bold", pad=4)
    ax.legend(frameon=False, fontsize=14, loc="upper right", ncol=2)
    ax.grid(axis="y", color="#D0D0D0", lw=.3, alpha=.5); despine(ax)

    p = f"{OUT}/Fig2_VOE_VON_Definition.png"
    fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=.04, facecolor="white")
    print(f"Saved: {p}")
    plt.close(fig)
    return

    # ===== Row 2: (e) EAJI timeseries, (f) EAJI → HFD bar =====
    ax = fig.add_subplot(gs[2, 0])
    colors_eaji = ["#2E7D32" if v>0 else "#1565C0" for v in eaji_ann]
    ax.bar(years, eaji_std, 0.8, color=colors_eaji, alpha=0.6, edgecolor="none", zorder=1)
    rm_eaji = pd.Series(eaji_std).rolling(11, center=True).mean().values
    ax.plot(years, rm_eaji, color="k", lw=2.5, label="11-yr running mean", zorder=3)
    sl_ea,ic_ea,_,p_ea,_=stats.linregress(years,eaji_ann)
    ax.plot(years, (sl_ea*years+ic_ea-eaji_ann.mean())/eaji_ann.std(ddof=1), color="#2E7D32", ls="--", lw=1.5, alpha=.7)
    ax.axhline(0, color="#999", lw=.8)
    ax.set_xlabel("Year"); ax.set_ylabel("EAJI (standardized)"); ax.set_xlim(Y0-1, Y1+1)
    ax.set_title("(e) EAJI: jet meridional displacement (Hong & Lu 2016)", loc="left", fontweight="bold", pad=4)
    ax.text(.98,.96, f"trend: {sl_ea*10:+.3f}/dec{star(p_ea)}", transform=ax.transAxes,
            fontsize=14, ha="right", va="top", fontweight="bold")
    ax.legend(frameon=False, fontsize=12); despine(ax)

    # (f) EAJI → HFD bar
    ax = fig.add_subplot(gs[2, 1])
    eaji_dt = detrend_arr(years, eaji_ann)
    eaji_dt_std = (eaji_dt-eaji_dt.mean())/eaji_dt.std(ddof=1)
    eaji_raw_r, eaji_dt_r = [], []
    for rn in regions:
        h_raw = (hfd_dur[rn]-np.mean(hfd_dur[rn]))/np.std(hfd_dur[rn],ddof=1)
        h_dt = detrend_arr(years, hfd_dur[rn]); h_dt = (h_dt-np.mean(h_dt))/np.std(h_dt,ddof=1)
        r1,p1 = stats.pearsonr(eaji_std,h_raw)
        r2,p2 = stats.pearsonr(eaji_dt_std,h_dt)
        eaji_raw_r.append((r1,p1)); eaji_dt_r.append((r2,p2))
    ax.bar(x_pos-w/2, [r[0] for r in eaji_raw_r], w, color="#2E7D32", alpha=.85, edgecolor="k", lw=.5, label="EAJI")
    ax.bar(x_pos+w/2, [r[0] for r in eaji_dt_r], w, color="#2E7D32", alpha=.40, edgecolor="#2E7D32", lw=1.0, hatch="//", label="EAJI (det.)")
    for i in range(len(regions)):
        for val,pval,xoff in [(eaji_raw_r[i][0],eaji_raw_r[i][1],-w/2),(eaji_dt_r[i][0],eaji_dt_r[i][1],w/2)]:
            s=star(pval)
            if s: ax.text(x_pos[i]+xoff, val+0.02, s, ha="center", fontsize=14, fontweight="bold", color="k")
    ax.axhline(0, color="k", lw=.6)
    ax.set_xticks(x_pos); ax.set_xticklabels([rn.replace("Korea-Japan","Korea-\nJapan").replace("S. China","S.\nChina") for rn in regions], fontsize=14)
    ax.set_ylabel("r(EAJI, HFD)"); ax.set_ylim(-0.3, 1.0)
    ax.set_title("(f) EAJI \u2192 HFD frequency", loc="left", fontweight="bold", pad=4)
    ax.legend(frameon=False, fontsize=14, loc="upper right", ncol=2)
    ax.grid(axis="y", color="#D0D0D0", lw=.3, alpha=.5); despine(ax)
    r_ze_eaji,_ = stats.pearsonr(ze_ann, eaji_ann)
    ax.text(1.02, 0.02, f"r(ZE, EAJI) = {r_ze_eaji:.2f}", transform=ax.transAxes,
            fontsize=14, ha="right", va="bottom", fontweight="bold", color="#555")

    for ext in ["png","pdf"]:
        p = f"{OUT}/Fig3_VOE_VON_HFD.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=.04, facecolor="white")
        print(f"Saved: {p}")
    plt.close(fig)

if __name__ == "__main__":
    main()
