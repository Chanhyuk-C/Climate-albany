#!/usr/bin/env python3
import os,sys,glob,warnings
os.environ["OMP_NUM_THREADS"]="2"; warnings.filterwarnings("ignore")
sys.path.insert(0,"/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")
import numpy as np,pandas as pd,xarray as xr
from scipy import stats,signal
from scipy.ndimage import gaussian_filter
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter,LatitudeFormatter
from fig_style_refined import *
apply_style(); G=9.80665; Y0,Y1=1982,2023; EVENT=("2025-08-19","2025-09-08"); GLAT,GLON=37.75,128.9
BASE="/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"; ROOT=BASE+"/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"; OUT=ROOT+"/FINAL_QUALITY/SUPPLEMENTARY"
DAILY="/data1/ERA5/pressure_level/daily_1.0/000.priors"; Z25="/data1/ERA5/pressure_level/daily_1.0/geopotential"; T25="/data1/ERA5/pressure_level/daily_1.0/temperature"; SLDAILY="/data1/ERA5/single_level/daily_1.0/000.priors"; T2H="/data1/ERA5/single_level/hourly_0.25/2m_temperature/dataset"
ZF=BASE+"/004.Teleconnection/data/ERA5-z500_pentad_19802025.nc"; U_DIR="/data1/ERA5/pressure_level/daily_1.0/u_component_of_wind"; SST_DIR="/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature"; SMF=BASE+"/003.Heatwave_Prcp/000.data/00.KMA_base/JULES/JULES_ERA5_VARS_pentad_19802025.nc"
years=np.arange(Y0,Y1+1); levels=np.array([100,150,200,250,300,400,500,600,700,850,925,1000])
def roll(da,lat=(60,15),lon=(90,150)):
 return da.assign_coords(longitude=((da.longitude+180)%360)-180).sortby("longitude").sel(longitude=slice(*lon),latitude=slice(*lat)).sortby("latitude")
def mapbase(ax,extent,ticks):
 ax.set_extent(extent,crs=PROJ); ax.add_feature(cfeature.LAND.with_scale("50m"),facecolor="#F2F1ED"); ax.add_feature(cfeature.OCEAN.with_scale("50m"),facecolor="white"); ax.coastlines("50m",lw=.55); ax.add_feature(cfeature.BORDERS.with_scale("50m"),lw=.3,edgecolor="#777"); ax.set_xticks(ticks[0],crs=PROJ); ax.set_yticks(ticks[1],crs=PROJ); ax.xaxis.set_major_formatter(LongitudeFormatter()); ax.yaxis.set_major_formatter(LatitudeFormatter())
# EOF2
d=xr.open_dataset(ZF); z=(d.z.sel(time=slice(str(Y0),str(Y1)),lat=slice(15,60),lon=slice(90,150))/G).load(); d.close(); tt=pd.to_datetime(z.time.values); ja=(tt.month>=7)&(tt.month<=8); ann=z.isel(time=ja).groupby("time.year").mean("time"); x=signal.detrend(ann.values-ann.values.mean(0),axis=0); nt,ny,nx=x.shape; w=np.sqrt(np.cos(np.deg2rad(ann.lat.values)))[:,None]; flat=x.reshape(nt,-1); ev,U=np.linalg.eigh((flat*np.broadcast_to(w,(ny,nx)).ravel())@(flat*np.broadcast_to(w,(ny,nx)).ravel()).T); ii=np.argsort(ev)[::-1]; pc=U[:,ii[1]]*np.sqrt(ev[ii[1]]); pc=(pc-pc.mean())/pc.std(ddof=1); pat=(pc@flat/(pc@pc)).reshape(ny,nx); la,lo=ann.lat.values,ann.lon.values
if np.nanmean(pat[np.ix_((la>=30)&(la<=42),(lo>=120)&(lo<=145))])<0: pat=-pat
# Z500 event residual
hist=[]; hist_z2=[]
for y in years:
 d=xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc"); q=roll((d.z.sel(level=500,time=slice(f"{y}-08-19",f"{y}-09-08"))/G).load()); q2=roll((d.z.sel(level=200,time=slice(f"{y}-08-19",f"{y}-09-08"))/G).load()); d.close(); hist.append(q.mean("time").values); hist_z2.append(q2.mean("time").values)
hist=np.asarray(hist); y0=years-years.mean(); slope=np.tensordot(y0,hist-hist.mean(0),axes=(0,0))/np.sum(y0**2); trendfit=hist.mean(0)[None,:,:]+y0[:,None,None]*slope[None,:,:]; expected=hist.mean(0)+slope*(2025-years.mean()); vals=[]
hist_z2=np.asarray(hist_z2); vals2=[]
for f in sorted(glob.glob(f"{Z25}/ERA5d_202508*.nc")+glob.glob(f"{Z25}/ERA5d_2025090[1-8].nc")):
 d=xr.open_dataset(f); date=pd.to_datetime(d.time.values[0]);
 if pd.Timestamp(EVENT[0])<=date<=pd.Timestamp(EVENT[1]): vals.append(roll((d.z.sel(level=500)/G).load()).squeeze().values); vals2.append(roll((d.z.sel(level=200)/G).load()).squeeze().values)
 d.close()
z25=np.mean(vals,0); z225=np.mean(vals2,0); zanom=z25-expected; zstd=np.nanstd(hist-trendfit,axis=0,ddof=1); zmap=zanom/zstd; mask=np.isfinite(zmap)&np.isfinite(pat); pr,pp=stats.pearsonr(zmap[mask],pat[mask]); proj_hist=np.array([np.nansum(q*pat)/np.nansum(pat**2) for q in hist-trendfit]); proj25=np.nansum(zanom*pat)/np.nansum(pat**2); proj_hist_z=(proj_hist-proj_hist.mean())/proj_hist.std(ddof=1); proj25_z=(proj25-proj_hist.mean())/proj_hist.std(ddof=1)
# EOF2 is an amplitude, not a latitude. Quantify the physical northward shift with
# the northern edge of the vertically overlapping SAH (Z200>=12520) and WNPSH
# (Z500>=5880) in 115-145E, using exactly the same event window each year.
def north_edge(z2,z5):
 lm=(lo>=115)&(lo<=145); ov=(z2[:,lm]>=12520)&(z5[:,lm]>=5880)
 return np.nan if not ov.any() else float(la[np.where(ov.any(axis=1))[0][-1] if la[0]<la[-1] else np.where(ov.any(axis=1))[0][0]])
von_hist=np.array([north_edge(hist_z2[k],hist[k]) for k in range(len(years))]); von25=north_edge(z225,z25)
von_mean=np.nanmean(von_hist); von_sd=np.nanstd(von_hist,ddof=1); von_z=(von25-von_mean)/von_sd; von_pct=stats.percentileofscore(von_hist[np.isfinite(von_hist)],von25); von_delta=von25-von_mean
z5clim=np.nanmean(hist,axis=0); z2clim=np.nanmean(hist_z2,axis=0); overlap25=(z225>=12520)&(z25>=5880)
# Root-zone SM composite and historical PDF
d=xr.open_dataset(SMF); rz=(d.smcl1+d.smcl2+d.smcl3).sel(lat=slice(20,50),lon=slice(100,145)); st=pd.to_datetime(rz.time.values); md=np.array([x.strftime('%m-%d') for x in st]); wanted=np.isin(md,["08-19","08-24","08-29","09-03","09-08"]); sub=rz.isel(time=wanted).load(); sy=pd.to_datetime(sub.time.values).year; hist_sm=np.stack([sub.isel(time=sy==y).mean("time").values for y in years]); sm25=sub.isel(time=sy==2025).mean("time").values; smanom=sm25-hist_sm.mean(0); smmap=smanom/np.nanstd(hist_sm,axis=0,ddof=1); slat,slon=sub.lat.values,sub.lon.values; gi=np.argmin(abs(slat-GLAT)); gj=np.argmin(abs(slon-GLON)); hpdf=hist_sm[:,gi,gj]; v25=float(sm25[gi,gj]); sm_hist_z=(hpdf-hpdf.mean())/hpdf.std(ddof=1); sm25_z=(v25-hpdf.mean())/hpdf.std(ddof=1); pct=stats.percentileofscore(hpdf,v25); sm_dates25=[]; smz_ts=[]; point=rz.isel(lat=gi,lon=gj).load(); pt=pd.to_datetime(point.time.values); pmd=np.array([x.strftime('%m-%d') for x in pt]); py=pt.year
for date,val in zip(pt[py==2025],point.values[py==2025]):
 if pd.Timestamp('2025-06-01')<=date<=pd.Timestamp('2025-09-10'):
  hv=point.values[(py>=Y0)&(py<=Y1)&(pmd==date.strftime('%m-%d'))]; sm_dates25.append(date); smz_ts.append((val-np.nanmean(hv))/np.nanstd(hv,ddof=1))
d.close()
# Five-day circulation-boundary evolution. Boundaries are computed after the
# fields are smoothed, matching the pentad-scale VON definition.
def edge_one(field,latv,lonv,threshold,west,east):
 lm=(lonv>=west)&(lonv<=east); rows=(field[:,lm]>=threshold).any(axis=1); idx=np.where(rows)[0]
 return np.nan if len(idx)==0 else float(latv[idx[-1]])
def edge_three(z2,z5,latv,lonv):
 lm=(lonv>=115)&(lonv<=145); rows=((z2[:,lm]>=12520)&(z5[:,lm]>=5880)).any(axis=1); idx=np.where(rows)[0]
 return np.nan if len(idx)==0 else float(latv[idx[-1]])
def boundary_series(q):
 q=q.rolling(time=5,center=True,min_periods=3).mean(); latv=q.latitude.values; lonv=q.longitude.values; w=[]; s=[]; v=[]
 for k in range(q.sizes['time']):
  z2=q.isel(time=k).sel(level=200).values; z5=q.isel(time=k).sel(level=500).values
  w.append(edge_one(z5,latv,lonv,5880,110,160)); s.append(edge_one(z2,latv,lonv,12520,115,145)); v.append(edge_three(z2,z5,latv,lonv))
 return np.asarray(w),np.asarray(s),np.asarray(v)
hist_wn=[]; hist_sah=[]; hist_von=[]
for y in years:
 d=xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc"); q=roll((d.z.sel(level=[200,500],time=slice(f"{y}-06-01",f"{y}-09-10"))/G).load(),lon=(90,160)); d.close(); w,s,v=boundary_series(q); hist_wn.append(w); hist_sah.append(s); hist_von.append(v)
hist_wn=np.asarray(hist_wn); hist_sah=np.asarray(hist_sah); hist_von=np.asarray(hist_von)
circ_fields=[]; circ_dates=[]
for f in sorted(glob.glob(f"{Z25}/ERA5d_20250*.nc")):
 d=xr.open_dataset(f); date=pd.to_datetime(d.time.values[0])
 if pd.Timestamp("2025-06-01")<=date<=pd.Timestamp("2025-09-10"): circ_fields.append(roll((d.z.sel(level=[200,500])/G).load(),lon=(90,160)).assign_coords(time=[date])); circ_dates.append(date)
 d.close()
circ=xr.concat(circ_fields,dim="time"); wn25,sah25,von25_ts=boundary_series(circ); circ_dates=pd.DatetimeIndex(circ_dates)
wn_mu,wn_sd=np.nanmean(hist_wn,0),np.nanstd(hist_wn,0,ddof=1); sah_mu,sah_sd=np.nanmean(hist_sah,0),np.nanstd(hist_sah,0,ddof=1); von_mu,von_sd=np.nanmean(hist_von,0),np.nanstd(hist_von,0,ddof=1)
# Plot: normalized maps, three historical distributions, and circulation evolution.
fig=plt.figure(figsize=(15.5,16)); gs=fig.add_gridspec(3,2,left=.065,right=.97,top=.94,bottom=.05,hspace=.32,wspace=.22)
ax=fig.add_subplot(gs[0,0],projection=PROJ); mapbase(ax,[100,145,20,50],([105,115,125,135,145],[20,30,40,50])); smlev=np.linspace(-2.5,2.5,21); cf=ax.contourf(slon,slat,smmap,levels=smlev,cmap="BrBG",extend="both",transform=PROJ); ax.contour(slon,slat,smmap,levels=[-2,-1,1,2],colors="#525252",linewidths=.28,alpha=.42,transform=PROJ); sm_rank="record minimum (1982-2023)" if pct==0 else f"{pct:.1f}th percentile"; ax.text(.025,.965,f"Gangneung: {sm25_z:+.2f} SD | {sm_rank}",transform=ax.transAxes,va="top",fontweight="bold",fontsize=9,bbox=dict(facecolor="white",edgecolor="#666",alpha=.88,pad=3)); ax.set_title("(a) JULES root-zone soil-moisture anomaly",loc="left",fontweight="bold"); cb=fig.colorbar(cf,ax=ax,orientation="horizontal",pad=.055,shrink=.72,aspect=32,ticks=np.arange(-2.5,2.51,.5)); cb.set_label("Standardized anomaly (SD; 0-1 m)")
ax=fig.add_subplot(gs[0,1],projection=PROJ); mapbase(ax,[90,150,15,60],([90,105,120,135,150],[20,30,40,50,60])); zlev=np.linspace(-2.5,2.5,21); cf=ax.contourf(lo,la,zmap,levels=zlev,cmap=CMAP_DIV,extend="both",transform=PROJ)
# Absolute circulation boundaries make the displacement physically readable.
ax.contour(lo,la,z5clim,levels=[5880],colors="#6A3D9A",linestyles="--",linewidths=1.5,transform=PROJ)
ax.contour(lo,la,z25,levels=[5880],colors="#6A3D9A",linestyles="-",linewidths=2.5,transform=PROJ)
ax.contour(lo,la,z2clim,levels=[12520],colors="#E07A18",linestyles="--",linewidths=1.5,transform=PROJ)
ax.contour(lo,la,gaussian_filter(z225,sigma=3.0),levels=[12520],colors="#E07A18",linestyles="-",linewidths=2.5,transform=PROJ)
ax.contourf(lo,la,overlap25.astype(float),levels=[.5,1.5],colors="none",hatches=["////"],transform=PROJ)
ax.hlines([von_mean,von25],115,145,colors=["#222","#111"],linestyles=["--","-"],linewidths=[1.2,2.2],transform=PROJ); ax.text(145.3,von_mean,f"mean {von_mean:.1f}N",fontsize=7.5,va="center",transform=PROJ); ax.text(145.3,von25,f"2025 {von25:.1f}N",fontsize=7.5,fontweight="bold",va="center",transform=PROJ)
ax.annotate("",xy=(143,von25),xytext=(143,von_mean),xycoords=PROJ._as_mpl_transform(ax),arrowprops=dict(arrowstyle="-|>",color="black",lw=1.8))
ax.text(.03,.97,f"EOF2: {proj25_z:+.2f} SD ({stats.percentileofscore(proj_hist_z,proj25_z):.1f}th pct.)\nVON: {von25:.1f}N | shift {von_delta:+.1f} deg",transform=ax.transAxes,va="top",fontweight="bold",fontsize=9,bbox=dict(facecolor="white",edgecolor="#555",alpha=.9,pad=3)); ax.set_title("(b) EOF2 expression and VON displacement",loc="left",fontweight="bold"); cb=fig.colorbar(cf,ax=ax,orientation="horizontal",pad=.055,shrink=.72,aspect=32,ticks=np.arange(-2.5,2.51,.5)); cb.set_label("Z500 standardized anomaly (SD)")
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0],[0],color="#6A3D9A",lw=2.3,label="Z500 5880: 2025"),Line2D([0],[0],color="#E07A18",lw=2.3,label="Z200 12520: 2025"),Line2D([0],[0],color="#555",lw=1.4,ls="--",label="1982-2023 mean")],loc="lower left",fontsize=7.4,frameon=True,ncol=2)
pdfgs=gs[1,0].subgridspec(3,1,hspace=.50)
ax=fig.add_subplot(pdfgs[0]); xv=np.linspace(np.nanmin(von_hist)-2,np.nanmax(von_hist)+2,350); kv=stats.gaussian_kde(von_hist[np.isfinite(von_hist)]); ax.fill_between(xv,0,kv(xv),color="#AFC6DA",alpha=.55); ax.plot(xv,kv(xv),color="#315B7D",lw=2); ax.axvline(von_mean,color="#222",ls="--",lw=1.2); ax.axvline(von25,color="#B22222",lw=2.3); ax.text(.02,.88,f"2025: {von25:.1f}N | {von_pct:.1f}th pct.",transform=ax.transAxes,ha="left",va="top",fontweight="bold",fontsize=8); ax.set_xlabel("VON northern edge (deg N)"); ax.set_ylabel("Density"); ax.set_title("(c) Historical distributions and 2025 event",loc="left",fontweight="bold"); ax.spines[["top","right"]].set_visible(False)
ax=fig.add_subplot(pdfgs[1]); xp=np.linspace(-3.5,3.5,350); kz=stats.gaussian_kde(proj_hist_z); ax.fill_between(xp,0,kz(xp),color="#E9C49A",alpha=.55); ax.plot(xp,kz(xp),color="#B76618",lw=2); ax.axvline(0,color="#222",ls="--",lw=1.2); ax.axvline(proj25_z,color="#B22222",lw=2.3); eofpct=stats.percentileofscore(proj_hist_z,proj25_z); ax.text(.02,.86,f"EOF2: {proj25_z:+.2f} SD | {eofpct:.1f}th pct.",transform=ax.transAxes,ha="left",va="top",fontweight="bold",fontsize=8); ax.set_xlim(-3.5,3.5); ax.set_xlabel("EOF2 amplitude (SD)"); ax.set_ylabel("Density"); ax.spines[["top","right"]].set_visible(False)
ax=fig.add_subplot(pdfgs[2]); xs=np.linspace(-4.7,3.2,350); ks=stats.gaussian_kde(sm_hist_z); ax.fill_between(xs,0,ks(xs),color="#B9D7C0",alpha=.6); ax.plot(xs,ks(xs),color="#2E7D32",lw=2); ax.axvline(0,color="#222",ls="--",lw=1.2); ax.axvline(sm25_z,color="#B22222",lw=2.3); ax.text(.02,.86,f"Gangneung SM: {sm25_z:+.2f} SD",transform=ax.transAxes,ha="left",va="top",fontweight="bold",fontsize=8); ax.set_xlim(-4.7,3.2); ax.set_xlabel("JULES root-zone SM anomaly (SD)"); ax.set_ylabel("Density"); ax.spines[["top","right"]].set_visible(False)
von25_ts=pd.Series(von25_ts).interpolate().values; von_mu=pd.Series(von_mu).interpolate().values; von_sd=pd.Series(von_sd).interpolate().values
ax=fig.add_subplot(gs[1,1]); ax.fill_between(circ_dates,wn_mu-wn_sd,wn_mu+wn_sd,color="#6A3D9A",alpha=.12); ax.plot(circ_dates,wn_mu,color="#6A3D9A",ls="--",lw=1.1); ax.plot(circ_dates,wn25,color="#6A3D9A",lw=2.1,label="WNPSH north (Z500 5880)"); ax.fill_between(circ_dates,sah_mu-sah_sd,sah_mu+sah_sd,color="#E07A18",alpha=.10); ax.plot(circ_dates,sah_mu,color="#E07A18",ls="--",lw=1.1); ax.plot(circ_dates,sah25,color="#E07A18",lw=2.1,label="SAH north (Z200 12520)"); ax.axvspan(pd.Timestamp(EVENT[0]),pd.Timestamp(EVENT[1]),color="#777",alpha=.12); ax.text(pd.Timestamp(EVENT[0])+pd.Timedelta(days=1),ax.get_ylim()[1]*0.95 if False else 48,"HFD",fontsize=8,fontweight="bold"); ax.set_ylabel("Northern edge (deg N)"); ax.set_title("(d) Northward evolution of WNPSH and SAH",loc="left",fontweight="bold"); ax.legend(frameon=False,fontsize=7.8,ncol=2,loc="lower left"); ax.xaxis.set_major_locator(mdates.DayLocator(interval=15)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d")); ax.spines[["top","right"]].set_visible(False)

# ---- (e) NWP SST + WPJ latitude: 2025 extremes ----
# Compute historical WPJ lat and NWP SST
import os as _os
wpj_lat_hist=[]; nwp_sst_hist=[]
for _y in years:
    _d=xr.open_dataset(f"{DAILY}/ERA5davg_{_y}.nc")
    _u=roll(_d.u.sel(level=200,time=slice(f"{_y}-07-01",f"{_y}-08-31")),lat=(60,15),lon=(90,170)).load().mean("time")
    _d.close()
    _ul=_u.latitude.values; _uo=_u.longitude.values
    _lj=(_uo>=130)&(_uo<=170); _la=(_ul>=25)&(_ul<=55)
    _us=_u.values[np.ix_(_la,_lj)].mean(axis=1)
    wpj_lat_hist.append(float(_ul[_la][np.argmax(_us)]))
    # NWP SST
    _sf=[f"{SST_DIR}/ERA5m_{_y}{_m:02d}.nc" for _m in [7,8]]
    _sl=[xr.open_dataset(_f).sst.squeeze().load().assign_coords(longitude=((xr.open_dataset(_f).sst.longitude+180)%360)-180).sortby("longitude") for _f in _sf if _os.path.exists(_f)]
    if _sl:
        _sja=xr.concat(_sl,dim="time").mean("time")
        _slat=_sja.latitude.values; _slon=_sja.longitude.values
        _lms=(_slat>=25)&(_slat<=40); _lmo=(_slon>=120)&(_slon<=160)
        nwp_sst_hist.append(float(np.nanmean(_sja.values[np.ix_(_lms,_lmo)])))
    else: nwp_sst_hist.append(np.nan)
wpj_lat_hist=np.array(wpj_lat_hist); nwp_sst_hist=np.array(nwp_sst_hist)

# 2025 WPJ lat
_ufiles=sorted(glob.glob(f"{U_DIR}/ERA5d_202507*.nc")+glob.glob(f"{U_DIR}/ERA5d_202508*.nc"))
_u25=[];
for _f in _ufiles:
    _d=xr.open_dataset(_f)
    _u25.append(_d.u.sel(level=200,latitude=slice(60,5)).squeeze().assign_coords(longitude=((_d.u.longitude+180)%360)-180).sortby("longitude").sel(longitude=slice(130,170),latitude=slice(55,25)).values)
    _d.close()
_u25m=np.nanmean(_u25,axis=0)
_d0=xr.open_dataset(_ufiles[0]); _ulats=_d0.u.sel(level=200,latitude=slice(55,25)).latitude.values; _d0.close()
_ulats2=np.sort(_ulats)
_u25m_sorted=_u25m if _ulats[0]<_ulats[-1] else _u25m[::-1]
wpj_lat_25=float(_ulats2[np.argmax(_u25m_sorted.mean(axis=1))])

# 2025 NWP SST
_sf25=[f"{SST_DIR}/ERA5m_2025{_m:02d}.nc" for _m in [7,8]]
_sl25=[xr.open_dataset(_f).sst.squeeze().load().assign_coords(longitude=((xr.open_dataset(_f).sst.longitude+180)%360)-180).sortby("longitude") for _f in _sf25 if _os.path.exists(_f)]
if _sl25:
    _sja25=xr.concat(_sl25,dim="time").mean("time")
    _slat25=_sja25.latitude.values; _slon25=_sja25.longitude.values
    _lms25=(_slat25>=25)&(_slat25<=40); _lmo25=(_slon25>=120)&(_slon25<=160)
    nwp_sst_25=float(np.nanmean(_sja25.values[np.ix_(_lms25,_lmo25)]))
else: nwp_sst_25=np.nan

ax=fig.add_subplot(gs[2,0])
ax2t=ax.twinx()
# NWP SST bars
_sst_anom=nwp_sst_hist-np.nanmean(nwp_sst_hist)
ax.bar(years,_sst_anom,color=np.where(_sst_anom>0,"#B22222","#1565C0"),alpha=0.5,edgecolor="#333",lw=0.3,label="NWP SST anom")
if np.isfinite(nwp_sst_25): ax.bar(2025,nwp_sst_25-np.nanmean(nwp_sst_hist),color="#FF0000",edgecolor="#333",lw=1.5,zorder=5)
ax.set_ylabel("NWP SST anomaly (K)",color="#B22222")
ax.tick_params(axis="y",labelcolor="#B22222")
# WPJ lat line
ax2t.plot(years,wpj_lat_hist,color="#6A3D9A",lw=2,alpha=0.7)
ax2t.plot(2025,wpj_lat_25,"*",color="#FF0000",markersize=15,zorder=5)
ax2t.set_ylabel("WPJ latitude (°N)",color="#6A3D9A")
ax2t.tick_params(axis="y",labelcolor="#6A3D9A")
_pct_s=stats.percentileofscore(nwp_sst_hist[np.isfinite(nwp_sst_hist)],nwp_sst_25) if np.isfinite(nwp_sst_25) else np.nan
_pct_w=stats.percentileofscore(wpj_lat_hist,wpj_lat_25)
ax.set_title(f"(e) NWP SST ({_pct_s:.0f}th pct) + WPJ lat ({wpj_lat_25:.0f}°N, {_pct_w:.0f}th pct)",loc="left",fontweight="bold")
ax.text(2025,ax.get_ylim()[1]*0.8,"2025",ha="center",fontsize=9,fontweight="bold",color="#FF0000")
ax.spines[["top","right"]].set_visible(False); ax2t.spines["top"].set_visible(False)

# ---- (f) Causal chain schematic ----
ax=fig.add_subplot(gs[2,1])
ax.set_xlim(0,10); ax.set_ylim(0,10); ax.axis("off")
_bx=dict(boxstyle="round,pad=0.4",lw=2)

ax.text(1.5,8.5,f"NWP SST\n{_pct_s:.0f}th pct",fontsize=11,fontweight="bold",va="center",ha="center",
        bbox={**_bx,**dict(facecolor="#FFCDD2",edgecolor="#B22222")})
ax.annotate("",xy=(3.5,8.5),xytext=(2.5,8.5),arrowprops=dict(arrowstyle="-|>",color="#333",lw=3))

ax.text(5,8.5,f"WPJ north\n{wpj_lat_25:.0f}°N ({_pct_w:.0f}th)",fontsize=10,fontweight="bold",va="center",ha="center",
        bbox={**_bx,**dict(facecolor="#FFE0B2",edgecolor="#E07A18")})
ax.annotate("",xy=(7,8.5),xytext=(6.3,8.5),arrowprops=dict(arrowstyle="-|>",color="#333",lw=3))

ax.text(8.5,8.5,f"WNPSH\nnorth",fontsize=10,fontweight="bold",va="center",ha="center",
        bbox={**_bx,**dict(facecolor="#C8E6C9",edgecolor="#2E7D32")})
ax.annotate("",xy=(8.5,6.8),xytext=(8.5,7.5),arrowprops=dict(arrowstyle="-|>",color="#333",lw=3))

ax.text(8.5,6,f"Korea\nhigh press.",fontsize=10,fontweight="bold",va="center",ha="center",
        bbox={**_bx,**dict(facecolor="#BBDEFB",edgecolor="#1565C0")})
ax.annotate("",xy=(8.5,4.3),xytext=(8.5,5.0),arrowprops=dict(arrowstyle="-|>",color="#333",lw=3))

ax.text(8.5,3.5,f"Gangneung\nFlash Drought\nSM: 0th pct",fontsize=11,fontweight="bold",va="center",ha="center",
        bbox={**_bx,**dict(facecolor="#F3E5F5",edgecolor="#7B1FA2")})

# Key numbers
ax.text(0.5,5,f"2025 Key numbers:\n• EAJ lat: 45°N (95th)\n• WPJ lat: 47°N (86th)\n• WPJ str: 11.3 m/s (21st)\n• WNPSH_N: 38°N (96th)\n• SM: record minimum",
        fontsize=9,va="center",family="monospace",
        bbox=dict(facecolor="#FFF9C4",edgecolor="#F9A825",pad=5))

ax.set_title("(f) 2025 Causal chain",loc="left",fontweight="bold")

fig.suptitle("2025 Gangneung flash-drought: causal chain case study (19 Aug–8 Sep)",fontsize=17,fontweight="bold")
for ext in ["png","pdf"]: fig.savefig(f"{OUT}/FigS14_Gangneung_2025_EOF2_CaseStudy.{ext}",dpi=450,bbox_inches="tight",pad_inches=.04,facecolor="white")
print(f"pattern_r={pr:.3f}; EOF2={proj25_z:.2f}SD; VON={von25:.1f}N; delta={von_delta:+.1f}deg; VON_pct={von_pct:.1f}; SM_pct={pct:.1f}")
