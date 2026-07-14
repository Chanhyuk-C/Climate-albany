#!/usr/bin/env python3
"""Fig4: EAJI controls ME (northward expansion).
ZE = SAH_east - WNPSH_west at 25-35N
ME = mean(SAH core Z200 + WNPSH core Z500)
(a) EAJI + ME time series  (b) Lead-lag: pentad ME vs HFD
(c) Overlap: EAJI weak vs strong  (d) w500: EAJI weak - strong
(e) Subsidence bar  (f) Correlation summary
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
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import *

apply_style()
plt.rcParams.update({"font.size": 16, "axes.labelsize": 16, "axes.titlesize": 17,
                     "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 15})

G = 9.80665; Y0, Y1 = 1982, 2025
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
U_DIR = "/data1/ERA5/pressure_level/daily_1.0/u_component_of_wind"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
DAILY_GPH = "/data1/ERA5/pressure_level/daily_1.0/geopotential"
DAILY_U = "/data1/ERA5/pressure_level/daily_1.0/u_component_of_wind"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1+1); nt = len(years)
MAP_EXT = [80, 160, 12, 52]

def roll_lon(da):
    return da.assign_coords(longitude=((da.longitude+180)%360)-180).sortby("longitude").sel(longitude=slice(-40,180))
def setup(ax, ext=MAP_EXT):
    ax.set_extent(ext, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F5F4F0")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#f0f4f8")
    ax.coastlines("50m", lw=.7, color="k", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=.35, edgecolor="k", zorder=5)
    ax.set_xticks(np.arange(80,165,15), crs=PROJ)
    ax.set_yticks([15,25,35,45], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=13, length=3.5, width=.7)
star = lambda p: "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else ""

HFD_R = {"S. China":(slice(20,35),slice(95,122)),
         "Korea-Japan":(slice(30,40),slice(125,142)),
         "Mongolia":(slice(38,50),slice(80,115))}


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
            lon_m = (lon_u >= 100) & (lon_u <= 150)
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
    eaji_lon = (uo >= 100) & (uo <= 150)
    n_box = (ul >= 40) & (ul <= 50); s_box = (ul >= 30) & (ul <= 40)
    wt_n = np.cos(np.deg2rad(ul[n_box])); wt_s = np.cos(np.deg2rad(ul[s_box]))
    un = u200.values[n_box][:, eaji_lon].mean(axis=1).astype(np.float64)
    us = u200.values[s_box][:, eaji_lon].mean(axis=1).astype(np.float64)
    if np.isnan(un).all():
        return np.nan
    return float(np.average(un, weights=wt_n) - np.average(us, weights=wt_s))


def jet_centerline_from_u20(u2d, lats, lons, threshold=20.0, lat_range=(30, 55)):
    """Return lon, center latitude of the U200>=threshold jet belt.

    At each longitude, find the southern and northern latitude crossings of
    U200=threshold and plot their midpoint as a single jet-position line.
    """
    lats = np.asarray(lats)
    lons = np.asarray(lons)
    lat_mask = (lats >= lat_range[0]) & (lats <= lat_range[1])
    lat_sub = lats[lat_mask]
    u_sub = np.asarray(u2d)[lat_mask, :]
    order = np.argsort(lat_sub)
    lat_asc = lat_sub[order]
    u_asc = u_sub[order, :]
    centers = np.full(len(lons), np.nan)
    for j in range(len(lons)):
        y = u_asc[:, j] - threshold
        good = np.isfinite(y)
        if good.sum() < 3:
            continue
        yy = y[good]
        ll = lat_asc[good]
        crossings = []
        for k in range(len(yy) - 1):
            if yy[k] == 0:
                crossings.append(ll[k])
            elif yy[k] * yy[k + 1] < 0:
                frac = -yy[k] / (yy[k + 1] - yy[k])
                crossings.append(ll[k] + frac * (ll[k + 1] - ll[k]))
        if len(crossings) >= 2:
            centers[j] = 0.5 * (min(crossings) + max(crossings))
        elif len(crossings) == 1 and np.nanmax(yy) >= 0:
            # Rare open-contour edge case: use the crossing plus the max-wind latitude.
            centers[j] = 0.5 * (crossings[0] + ll[np.nanargmax(yy)])
    valid = np.isfinite(centers)
    if valid.sum() >= 5:
        # Light smoothing in longitude so individual gridpoint wiggles do not dominate.
        centers = pd.Series(centers).rolling(5, center=True, min_periods=2).mean().values
    return lons, centers

def main():
    print("Loading data...", flush=True)
    jetlat_arr, ze_ann, me_ann = [], [], []
    z200_all, z500_all, w500_all, u200_all = [], [], [], []
    # For overlap contours (Z200+Z850 based)
    ov_freq_all = []

    for year in years:
        if year <= 2023:
            ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
            sel = dict(latitude=slice(60,5), time=slice(f"{year}-07-01",f"{year}-08-31"))
            z200 = roll_lon((ds["z"].sel(level=200, **sel)/G).load())
            z500 = roll_lon((ds["z"].sel(level=500, **sel)/G).load())
            u200 = roll_lon(ds["u"].sel(level=200, **sel).load())
            w500 = roll_lon(ds["w"].sel(level=500, **sel).load())
            ds.close()
        else:
            fz = sorted(glob.glob(f"{DAILY_GPH}/ERA5d_{year}07*.nc") +
                        glob.glob(f"{DAILY_GPH}/ERA5d_{year}08*.nc"))
            fu = sorted(glob.glob(f"{DAILY_U}/ERA5d_{year}07*.nc") +
                        glob.glob(f"{DAILY_U}/ERA5d_{year}08*.nc"))
            ds_z = xr.open_mfdataset(fz, combine="by_coords")
            ds_u = xr.open_mfdataset(fu, combine="by_coords")
            zr = ds_z["z"].sel(latitude=slice(60,5)).load()
            zr = zr.assign_coords(longitude=((zr.longitude+180)%360)-180).sortby("longitude").sel(longitude=slice(-40,180))
            z200 = zr.sel(level=200)/G; z500 = zr.sel(level=500)/G
            ur = ds_u["u"].sel(latitude=slice(60,5)).load()
            ur = ur.assign_coords(longitude=((ur.longitude+180)%360)-180).sortby("longitude").sel(longitude=slice(-40,180))
            u200 = ur.sel(level=200); w500 = None
            ds_z.close(); ds_u.close()

        ld = z200.latitude.values; lo = z200.longitude.values
        td = pd.to_datetime(z200.time.values)
        z2m = z200.mean("time").values; z5m = z500.mean("time").values
        u2m = u200.mean("time").values
        z200_all.append(z2m); z500_all.append(z5m); u200_all.append(u2m)
        w500_all.append(w500.mean("time").values if w500 is not None else None)

        jetlat_arr.append(compute_eaji(year, DAILY, U_DIR))
        # U200(40-50N, 100-150E) - U200(30-40N, 100-150E)
        # ZE
        lat_band=(ld>=25)&(ld<=35)
        sm=z2m[lat_band]>=12480
        sah_east=lo[sm.any(axis=0)].max() if sm.any() else 70.0
        lon_e=lo>=100; wm=z5m[lat_band][:,lon_e]>=5880
        wnp_west=lo[lon_e][wm.any(axis=0)].min() if wm.any() else 180.0
        ze_ann.append(sah_east-wnp_west)

        # ME (full extent of each system)
        lat_m=(ld>=15)&(ld<=50)
        sah_lon=(lo>=30)&(lo<=140); wnp_lon=(lo>=100)&(lo<=180)
        sah_core=ld[lat_m][np.argmax(z2m[np.ix_(lat_m,sah_lon)].mean(axis=1))]
        wnp_core=ld[lat_m][np.argmax(z5m[np.ix_(lat_m,wnp_lon)].mean(axis=1))]
        me_ann.append((sah_core+wnp_core)/2)

        # Overlap freq (Z200+Z850 for contour visualization)
        ov_sum=np.zeros((len(ld),len(lo))); ov_cnt=0
        ps=pd.Timestamp(f"{year}-07-01")
        while ps<=pd.Timestamp(f"{year}-08-26"):
            pe=ps+pd.Timedelta(days=4); m=(td>=ps)&(td<=pe)
            if m.sum()==0: ps+=pd.Timedelta(days=5); continue
            z2p=z200.isel(time=m).mean("time").values; z5p=z500.isel(time=m).mean("time").values
            ov=(z2p>=12480)&(z5p>=5880)
            ov_sum+=ov.astype(float); ov_cnt+=1
            ps+=pd.Timedelta(days=5)
        ov_freq_all.append(ov_sum/max(ov_cnt,1)*100)
        print(f"  {year}", end=" ", flush=True)
    print()

    jetlat_arr=np.array(jetlat_arr); ze_ann=np.array(ze_ann); me_ann=np.array(me_ann)
    z200_all=np.array(z200_all); z500_all=np.array(z500_all); u200_all=np.array(u200_all)
    ov_freq_all=np.array(ov_freq_all)
    w500_valid=[i for i in range(nt) if w500_all[i] is not None]
    w500_arr=np.array([w500_all[i] for i in w500_valid])

    jetlat_std=(jetlat_arr-jetlat_arr.mean())/jetlat_arr.std(ddof=1)
    me_std=(me_ann-me_ann.mean())/me_ann.std(ddof=1)

    # EAJI quartiles
    n_q=nt//4; jetlat_rank=np.argsort(jetlat_arr)
    jetlat_lo=jetlat_rank[:n_q]; jetlat_hi=jetlat_rank[-n_q:]

    # HFD
    HF=BASE+"/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc"
    ds=xr.open_dataset(HF); hfd=ds["HFD"].sel(time=slice(f"{Y0}",f"{Y1}")).load(); ds.close()
    times=pd.to_datetime(hfd.time.values); ja=(times.month>=7)&(times.month<=8)
    hfd_ja=hfd.isel(time=ja); ja_t=times[ja]
    hfd_dur={}
    for rn,(la,lo_) in HFD_R.items():
        h=hfd_ja.sel(lat=la,lon=lo_)
        hfd_dur[rn]=np.array([(h.isel(time=ja_t.year==yr).values>0.5).sum(0).mean() for yr in years])

    # ============================================================
    print("Plotting...", flush=True)
    fig = plt.figure(figsize=(16, 16.5))
    gs = fig.add_gridspec(3, 2, left=.075, right=.975, top=.965, bottom=.06,
                          hspace=.40, wspace=.22,
                          height_ratios=[0.78, 1.0, 0.72])

    # (a) EAJI jet position map: one centerline per year.
    ax = fig.add_subplot(gs[0, 0], projection=PROJ)
    setup(ax)
    cmap_yr = mcolors.LinearSegmentedColormap.from_list(
        "jet_year", ["#2166AC", "#67A9CF", "#D1E5F0", "#FFFFFF", "#FDDBC7", "#EF8A62", "#B2182B"]
    )
    norm_yr = mcolors.TwoSlopeNorm(vmin=Y0, vcenter=2002, vmax=Y1)
    jet_center_all = []
    lon_line = lo
    for i in range(nt):
        _, jet_lat = jet_centerline_from_u20(u200_all[i], ld, lo, threshold=20.0, lat_range=(30, 55))
        jet_center_all.append(jet_lat)
    jet_center_all = np.array(jet_center_all, dtype=float)
    jet_center_sm = np.full_like(jet_center_all, np.nan, dtype=float)
    for j in range(jet_center_all.shape[1]):
        jet_center_sm[:, j] = pd.Series(jet_center_all[:, j]).rolling(5, center=True, min_periods=3).mean().values
    for i, yr in enumerate(years):
        if np.isnan(jet_center_sm[i]).all():
            continue
        ax.plot(lon_line, jet_center_sm[i], color=cmap_yr(norm_yr(yr)), lw=1.45, alpha=.9,
                transform=PROJ, zorder=5+i*.01)
    u_clim_a = np.nanmean(u200_all, axis=0)
    lon_clim, jet_clim = jet_centerline_from_u20(u_clim_a, ld, lo, threshold=20.0, lat_range=(30, 55))
    ax.plot(lon_clim, jet_clim, color="k", lw=3.3, transform=PROJ, zorder=9)
    ax.plot([80, 160], [33, 33], color="#333", lw=1, ls="--", transform=PROJ, zorder=6)

    # Actual EAJI definition boxes: 100-150E, north minus south.
    ax.add_patch(Rectangle((100, 40), 50, 10, lw=2.6, edgecolor="#2E7D32", facecolor="none",
                           transform=PROJ, zorder=10))
    ax.add_patch(Rectangle((100, 30), 50, 10, lw=2.6, edgecolor="#2E7D32", facecolor="none", ls="--",
                           transform=PROJ, zorder=10))
    ax.legend([Line2D([], [], color="k", lw=3.3),
               Line2D([], [], color=cmap_yr(norm_yr(Y0)), lw=1.6),
               Line2D([], [], color=cmap_yr(norm_yr(Y1)), lw=1.8)],
              ["Clim.", str(Y0), str(Y1)],
              loc="lower left", fontsize=13, frameon=True, fancybox=True,
              framealpha=.92, edgecolor="#bbb", handlelength=2.0)
    ax.set_title("(a) EAJI jet centerline (5-yr running mean)", loc="left", fontweight="bold", pad=4)

    sm_yr = plt.cm.ScalarMappable(cmap=cmap_yr, norm=norm_yr); sm_yr.set_array([])
    pos_a = gs[0, 0].get_position(fig)
    cax_a = fig.add_axes([pos_a.x0 + 0.20*pos_a.width, pos_a.y0 - 0.030,
                          0.60*pos_a.width, 0.012])
    cb_a = fig.colorbar(sm_yr, cax=cax_a, orientation="horizontal")
    cb_a.set_label("Year", fontsize=12, labelpad=1)
    cb_a.ax.tick_params(labelsize=11, length=3)
    cb_a.set_ticks(np.arange(1985, 2030, 10))
    cb_a.outline.set_linewidth(.45)

    # (b) Lead-lag: sub-monthly ME vs HFD
    ax = fig.add_subplot(gs[0, 1])
    periods=[('eJul','07-01','07-15'),('lJul','07-16','07-31'),
             ('eAug','08-01','08-15'),('lAug','08-16','08-31')]
    me_sub={p[0]:[] for p in periods}
    hfd_sub={rn:{p[0]:[] for p in periods} for rn in ['Korea-Japan']}
    hfd_times=pd.to_datetime(hfd.time.values)
    for yi in range(nt):
        year=years[yi]
        if year>2023:
            for pn,_,_ in periods:
                me_sub[pn].append(np.nan)
                for rn in ['Korea-Japan']: hfd_sub[rn][pn].append(np.nan)
            continue
        ds2=xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        sel2=dict(latitude=slice(60,5),time=slice(f"{year}-06-01",f"{year}-08-31"))
        z2_=roll_lon((ds2["z"].sel(level=200,**sel2)/G).load())
        z5_=roll_lon((ds2["z"].sel(level=500,**sel2)/G).load())
        ds2.close()
        ld2=z2_.latitude.values; lo2=z2_.longitude.values; td2=pd.to_datetime(z2_.time.values)
        lat_m2=(ld2>=15)&(ld2<=50)
        sah_lon2=(lo2>=30)&(lo2<=140); wnp_lon2=(lo2>=100)&(lo2<=180)
        for pn,start,end in periods:
            ps=pd.Timestamp(f'{year}-{start}'); pe=pd.Timestamp(f'{year}-{end}')
            m=(td2>=ps)&(td2<=pe)
            if m.sum()==0: me_sub[pn].append(np.nan); continue
            z2p=z2_.isel(time=m).mean("time").values; z5p=z5_.isel(time=m).mean("time").values
            sc=ld2[lat_m2][np.argmax(z2p[np.ix_(lat_m2,sah_lon2)].mean(axis=1))]
            wc=ld2[lat_m2][np.argmax(z5p[np.ix_(lat_m2,wnp_lon2)].mean(axis=1))]
            me_sub[pn].append((sc+wc)/2)
            hm=(hfd_times>=ps)&(hfd_times<=pe)
            for rn,(la,lo_) in [('Korea-Japan',(slice(30,40),slice(125,142)))]:
                if hm.sum()>0:
                    hfd_sub[rn][pn].append((hfd.isel(time=hm).sel(lat=la,lon=lo_).values>0.5).sum(0).mean())
                else: hfd_sub[rn][pn].append(np.nan)
    for pn in me_sub: me_sub[pn]=np.array(me_sub[pn])
    for rn in hfd_sub:
        for pn in hfd_sub[rn]: hfd_sub[rn][pn]=np.array(hfd_sub[rn][pn])

    pnames=[p[0] for p in periods]
    # Plot: ME period → Korea-Japan HFD(eAug)
    hfd_target = 'eAug'
    r_kj_lead = []
    for vp in pnames:
        m=np.isfinite(me_sub[vp])&np.isfinite(hfd_sub['Korea-Japan'][hfd_target])
        r,p=stats.pearsonr(me_sub[vp][m],hfd_sub['Korea-Japan'][hfd_target][m]) if m.sum()>=10 else (np.nan,1)
        r_kj_lead.append(r)

    x_p=np.arange(len(pnames)); wb=0.6
    ax.bar(x_p, r_kj_lead, wb, color=C_KR, alpha=.85, edgecolor="k", lw=.5, label="Korea-Japan HFD (eAug)")
    for i in range(len(pnames)):
        if np.isfinite(r_kj_lead[i]) and abs(r_kj_lead[i])>0.25:
            ax.text(x_p[i], r_kj_lead[i]+0.02, f"{r_kj_lead[i]:.2f}", ha="center", fontsize=16, fontweight="bold")
    ax.axhline(0, color="k", lw=.6)
    ax.set_ylim(0, max(0.42, np.nanmax(r_kj_lead) + 0.08))
    ax.set_xticks(x_p); ax.set_xticklabels(['early\nJul','late\nJul','early\nAug','late\nAug'], fontsize=15)
    ax.set_ylabel("r(ME period, HFD eAug)")
    ax.set_title("(b) ME lead time \u2192 early Aug HFD", loc="left", fontweight="bold", pad=4)
    ax.legend(frameon=False, fontsize=15, loc="upper right", handlelength=1.4)
    ax.grid(axis="y", color="#D0D0D0", lw=.3, alpha=.5); despine(ax)

    # (c) Overlap: EAJI weak vs strong
    ax = fig.add_subplot(gs[1, 0], projection=PROJ)
    setup(ax)
    # jetlat_hi = jet north → overlap expands, jetlat_lo = jet south → overlap restricted
    ov_weak=ov_freq_all[jetlat_hi].mean(0); ov_strong=ov_freq_all[jetlat_lo].mean(0)
    ov_levs=[10,20,40]
    cs_w=ax.contour(lo,ld,ov_weak,levels=ov_levs,colors=["#D32F2F"],
                    linewidths=[1.5,2.0,2.8],transform=PROJ,zorder=6)
    ax.clabel(cs_w,ov_levs,fontsize=15,fmt="%d%%")
    cs_s=ax.contour(lo,ld,ov_strong,levels=ov_levs,colors=["k"],
                    linewidths=[1.5,2.0,2.8],transform=PROJ,zorder=6)
    ax.clabel(cs_s,ov_levs,fontsize=15,fmt="%d%%")
    ax.plot([80,160],[33,33],color="#333",lw=1,ls="--",transform=PROJ,zorder=7)
    ax.legend([Line2D([],[],color="#D32F2F",lw=2.5),Line2D([],[],color="k",lw=2.5)],
              ["Overlap (Jet north)","Overlap (Jet south)"],
              loc="lower left",fontsize=15,frameon=True,fancybox=True,framealpha=0.94,edgecolor="#bbb",handlelength=2.0)
    ax.set_title(f"(c) Overlap: Jet north vs south (top/bot {n_q} yrs)",
                 loc="left",fontweight="bold",pad=4)

    # (d) w500: EAJI weak - strong
    ax = fig.add_subplot(gs[1, 1], projection=PROJ)
    setup(ax)
    jetlat_lo_w=[i for i in jetlat_lo if i in w500_valid]
    jetlat_hi_w=[i for i in jetlat_hi if i in w500_valid]
    # Jet north - south (high lat - low lat)
    w_jn=w500_arr[[w500_valid.index(i) for i in jetlat_hi_w]].mean(0)
    w_js=w500_arr[[w500_valid.index(i) for i in jetlat_lo_w]].mean(0)
    w_diff=w_jn-w_js
    w_lvs=np.arange(-0.025,0.026,0.0025); w_lvs=w_lvs[w_lvs!=0]
    cf2=ax.contourf(lo,ld,w_diff,levels=w_lvs,cmap="BrBG_r",transform=PROJ,extend="both",zorder=2)
    u_clim=u200_all.mean(0)
    u_jn=u200_all[jetlat_hi].mean(0); u_js=u200_all[jetlat_lo].mean(0)
    ax.contour(lo,ld,u_clim,levels=[20],colors=["k"],linewidths=2.5,transform=PROJ,zorder=6)
    ax.contour(lo,ld,u_jn,levels=[20],colors=["#D32F2F"],linewidths=2.0,transform=PROJ,zorder=6)
    ax.contour(lo,ld,u_js,levels=[20],colors=["#1565C0"],linewidths=2.0,transform=PROJ,zorder=6)
    ax.plot([80,160],[33,33],color="#333",lw=1,ls="--",transform=PROJ,zorder=7)
    ax.legend([Line2D([],[],color="k",lw=2.5),Line2D([],[],color="#D32F2F",lw=2),
               Line2D([],[],color="#1565C0",lw=2)],
              ["Clim.","Jet north","Jet south"],
              loc="lower left",fontsize=15,frameon=True,fancybox=True,framealpha=0.94,edgecolor="#bbb",handlelength=2.0)
    ax.set_title("(d) Jet north - south (w500, U200)",loc="left",fontweight="bold",pad=4)

    r1_bot=gs[1,0].get_position(fig).y0
    cax2=fig.add_axes([0.22,r1_bot-0.030,0.56,0.016])
    cb2=fig.colorbar(cf2,cax=cax2,orientation="horizontal",extend="both")
    cb2.set_label("w500 diff: Jet north \u2013 south (Pa/s; + = subsidence)",fontsize=15,labelpad=2)
    cb2.ax.tick_params(labelsize=12); cb2.outline.set_linewidth(.55)

    # (e) Newly calculated EAJI and ME index.
    ax = fig.add_subplot(gs[2, 0])
    eaji_std = (jetlat_arr - np.nanmean(jetlat_arr)) / np.nanstd(jetlat_arr, ddof=1)
    me_std_e = (me_ann - np.nanmean(me_ann)) / np.nanstd(me_ann, ddof=1)
    ax.plot(years, eaji_std, color="#2E7D32", lw=2.0, marker="s", ms=3.8,
            mfc="#2E7D32", mec="white", mew=.4, label="EAJI (100-150E)", zorder=3)
    ax.plot(years, me_std_e, color="k", lw=2.0, marker="o", ms=3.8,
            mfc="k", mec="white", mew=.4, label="ME", zorder=4)
    ax.axhline(0, color="#777", lw=1.0, ls="--", zorder=1)
    m_corr = np.isfinite(eaji_std) & np.isfinite(me_std_e)
    r_em, p_em = stats.pearsonr(eaji_std[m_corr], me_std_e[m_corr])
    m_tr = np.isfinite(jetlat_arr)
    sl_eaji, ic_eaji, _, p_eaji_tr, _ = stats.linregress(years[m_tr], jetlat_arr[m_tr])
    ax.text(.02, .96,
            f"r(EAJI, ME) = {r_em:+.2f}{star(p_em)}\nEAJI trend: {sl_eaji*10:+.2f} m/s/dec{star(p_eaji_tr)}",
            transform=ax.transAxes, ha="left", va="top", fontsize=13, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=.78, pad=2.0))
    ax.set_xlim(Y0-1, Y1+1)
    ax.set_xlabel("Year")
    ax.set_ylabel("Standardized anomaly")
    ax.set_title("(e) EAJI and ME index", loc="left", fontweight="bold", pad=4)
    ax.legend(frameon=False, fontsize=13, loc="lower right")
    ax.grid(axis="y", color="#D0D0D0", lw=.3, alpha=.5)
    despine(ax)

    # (f) Correlation summary
    ax = fig.add_subplot(gs[2, 1]); ax.axis("off")
    ze_std=(ze_ann-np.nanmean(ze_ann))/np.nanstd(ze_ann,ddof=1)
    indices={"EAJI":jetlat_arr,"ZE":ze_ann,"ME":me_ann}
    rows=[["","EAJI","ZE","ME"]]
    for nm in ["ZE","ME"]:
        row=[nm]
        for nm2 in ["EAJI","ZE","ME"]:
            if nm==nm2: row.append("--")
            else:
                m=np.isfinite(indices[nm])&np.isfinite(indices[nm2])
                r,p=stats.pearsonr(indices[nm][m],indices[nm2][m])
                row.append(f"{r:+.2f}{star(p)}")
        rows.append(row)
    rows.append(["","","",""])
    for rn in HFD_R:
        hd_s=(hfd_dur[rn]-hfd_dur[rn].mean())/hfd_dur[rn].std(ddof=1)
        row=[f"{rn} HFD"]
        for nm2 in ["EAJI","ZE","ME"]:
            m=np.isfinite(hd_s)&np.isfinite(indices[nm2])
            r,p=stats.pearsonr(indices[nm2][m],hd_s[m])
            row.append(f"{r:+.2f}{star(p)}")
        rows.append(row)
    col_w=[0.28,0.24,0.24,0.24]
    for ri,row in enumerate(rows):
        y=0.92-ri*0.11
        for ci,val in enumerate(row):
            x=sum(col_w[:ci])+col_w[ci]/2
            fw="bold" if ri==0 or ci==0 else "normal"
            fs=14 if ri==0 or ci==0 else 13
            col="k"
            if ri>0 and ci>0 and val not in ("--",""):
                try:
                    rv=float(val.replace("*",""))
                    if abs(rv)>=0.4: col="#D32F2F" if rv>0 else "#1565C0"
                except: pass
            ax.text(x,y,val,transform=ax.transAxes,fontsize=fs,ha="center",va="center",fontweight=fw,color=col)
    ax.plot([0.02,0.98],[0.88,0.88],color="k",lw=0.8,transform=ax.transAxes,clip_on=False)
    ax.plot([0.02,0.98],[0.58,0.58],color="#ccc",lw=0.5,transform=ax.transAxes,clip_on=False)
    ax.set_title("(f) Correlation summary",loc="left",fontweight="bold",pad=4)

    for ext in ["png","pdf"]:
        p=f"{OUT}/Fig4_VOE_VON_mechanism.{ext}"
        fig.savefig(p,dpi=450,bbox_inches="tight",pad_inches=.04,facecolor="white")
        print(f"Saved: {p}")
    plt.close(fig)

if __name__ == "__main__":
    main()
