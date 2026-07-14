"""
Fig4: Seasonal SST Predictors for the Two Flash Drought Pathways

Layout: 2 rows × 3 cols
Pathway 1 (KJ, blue) — row 0:
  (a) Global SST regression on Z200_KJ: MAM SST map
  (b) Phil SST (MAM) vs Z200_KJ (JA) scatter [LOYO]
  (c) Z200_KJ LOYO prediction vs observed KJ HFD time series

Pathway 2 (SEC, red) — row 1:
  (d) Global SST regression on Z200_EA: DJF SST map
  (e) SCS SST (DJF) vs Z200_EA (JA) scatter [LOYO]
  (f) Z200_EA LOYO prediction vs observed SEC HFD time series
"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np
import xarray as xr
from scipy import stats
from eofs.standard import Eof
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
import matplotlib.patches as mpatches
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
                '/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/scripts')
from fig_style_refined import (apply_style, PROJ, CMAP_DIV, setup_map,
                                sig_label, despine, C_P1, C_P2)

BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
SST_DIR = '/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature'
HFD_NC  = f'{BASE}/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc'
OUT_DIR = f'{BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/v2_seesaw'
YEARS   = np.arange(1982, 2024)

apply_style()

def detrend(yr, v):
    return v - np.polyval(np.polyfit(yr, v, 1), yr)

def lwm(d2, la, lo, a, b, c, d):
    lm=(la>=a)&(la<=b); om=(lo>=c)&(lo<=d)
    sub=d2[lm,:][:,om].astype(float)
    w=np.cos(np.deg2rad(la[lm]))
    wt=np.broadcast_to(w[:,None],sub.shape).copy(); wt[np.isnan(sub)]=0.0; tw=wt.sum()
    return np.nansum(sub*wt)/tw if tw>0 else np.nan

def loyo(x, y):
    n=len(x); pred=np.full(n, np.nan)
    for i in range(n):
        m=np.ones(n, bool); m[i]=False
        sl,ic=np.polyfit(x[m],y[m],1)
        pred[i]=sl*x[i]+ic
    ok=np.isfinite(pred)&np.isfinite(y)
    r,p=stats.pearsonr(pred[ok],y[ok])
    return r,p,pred

# ── 1. Load HFD ────────────────────────────────────────────────────────────────
print('Loading HFD...')
ds=xr.open_dataset(HFD_NC); freq=ds['HFD']
lat_h=ds['lat'].values; lon_h=ds['lon'].values
lon360=np.where(lon_h<0,lon_h+360,lon_h)
times=pd.DatetimeIndex(ds['time'].values); yrs_h=times.year; mos_h=times.month

def hfd_ja(la_s,la_n,lo_w,lo_e):
    lm=(lat_h>=la_s)&(lat_h<=la_n); om=(lon360>=lo_w)&(lon360<=lo_e)
    w=np.cos(np.deg2rad(lat_h[lm])); out=[]
    for yr in YEARS:
        mask=(yrs_h==yr)&((mos_h==7)|(mos_h==8))
        arr=freq.isel(time=mask).values; sub=arr[:,lm,:][:,:,om].astype(float)
        wt=np.broadcast_to(w[None,:,None],sub.shape).copy(); wt[np.isnan(sub)]=0.0
        tw=float(wt.sum()); out.append(float(np.nansum(sub*wt)/tw) if tw>0 else np.nan)
    return np.array(out)

hfd_sec=hfd_ja(20,35,95,122)
hfd_kj=(hfd_ja(30,45,130,145)+hfd_ja(33,43,125,132))/2
ds.close()

# ── 2. Load Z200 JA ────────────────────────────────────────────────────────────
print('Loading Z200...')
gph200_JA=[]; lat_g=lon_g=None
for yr in YEARS:
    g2=[]
    for mo in [7,8]:
        dsg=xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z=dsg['z'].squeeze()
        if lat_g is None: lat_g=z.latitude.values; lon_g=z.longitude.values
        lv='level' if 'level' in z.dims else 'pressure_level'
        g2.append(z.sel({lv:200}).values/9.80665); dsg.close()
    gph200_JA.append(np.mean(g2,0))
gph200_JA=np.array(gph200_JA)

z200kj=np.array([lwm(gph200_JA[i],lat_g,lon_g,36,50,116,136) for i in range(len(YEARS))])
z200ea=np.array([lwm(gph200_JA[i],lat_g,lon_g,24,36,111,131) for i in range(len(YEARS))])

# ── EOF (PC1, PC2) ────────────────────────────────────────────────────────────
print('Computing EOF...')
lat_eof=(lat_g>=20)&(lat_g<=60); lon_eof=(lon_g>=80)&(lon_g<=160)
z200_eof_field=gph200_JA[:,lat_eof,:][:,:,lon_eof]
lat_e=lat_g[lat_eof]; lon_e=lon_g[lon_eof]
nlat_e,nlon_e=len(lat_e),len(lon_e)
z200_eof_dt=np.full_like(z200_eof_field,np.nan)
for ii in range(nlat_e):
    for jj in range(nlon_e):
        v=z200_eof_field[:,ii,jj]
        if np.all(np.isfinite(v)): z200_eof_dt[:,ii,jj]=detrend(YEARS,v)
z200_w=z200_eof_dt*np.sqrt(np.cos(np.deg2rad(lat_e)))[None,:,None]
nyr=len(YEARS); z200_flat=z200_w.reshape(nyr,-1); ok_eof=np.all(np.isfinite(z200_flat),0)
solver=Eof(z200_flat[:,ok_eof])
pcs=solver.pcs(npcs=4,pcscaling=1)
pc1,pc2=pcs[:,0],pcs[:,1]
dt=lambda v: detrend(YEARS,v)
if stats.pearsonr(pc1,dt(z200kj))[0]<0: pc1=-pc1
if stats.pearsonr(pc2,dt(z200ea))[0]<0: pc2=-pc2
# --- use PHYSICAL box indices as pathway indices (no EOF) ---
pc1=dt(z200kj); pc1=pc1/pc1.std()
pc2=dt(z200ea); pc2=pc2/pc2.std()

# ── 3. Load SST — global field for regression maps ────────────────────────────
print('Loading SST...')
# Pathway 1: MAM Phil SST
sst_mam_global=[]; sst_lat=sst_lon=None
phil_sst=[]
# Pathway 2: DJF SCS SST (DJF of preceding year)
sst_djf_global=[]; scs_sst=[]

for yr in YEARS:
    # MAM = Mar,Apr,May of same year
    mam=[]
    for mo in [3,4,5]:
        ds=xr.open_dataset(f'{SST_DIR}/ERA5m_{yr}{mo:02d}.nc')
        s=ds['sst'].squeeze().values
        if sst_lat is None: sst_lat=ds['sst'].latitude.values; sst_lon=ds['sst'].longitude.values
        mam.append(s); ds.close()
    mam_mean=np.nanmean(mam,axis=0)
    sst_mam_global.append(mam_mean)
    phil_sst.append(lwm(mam_mean,sst_lat,sst_lon,5,20,120,150))

    # DJF = Dec(yr-1), Jan(yr), Feb(yr)
    djf=[]
    for (y2,m2) in [(yr-1,12),(yr,1),(yr,2)]:
        ds=xr.open_dataset(f'{SST_DIR}/ERA5m_{y2}{m2:02d}.nc')
        djf.append(ds['sst'].squeeze().values); ds.close()
    djf_mean=np.nanmean(djf,axis=0)
    sst_djf_global.append(djf_mean)
    scs_sst.append(lwm(djf_mean,sst_lat,sst_lon,5,25,105,122))

sst_mam_global=np.array(sst_mam_global)
sst_djf_global=np.array(sst_djf_global)
phil_sst=np.array(phil_sst)
scs_sst=np.array(scs_sst)

dt=lambda v: detrend(YEARS,v)
phil_dt=dt(phil_sst); scs_dt=dt(scs_sst)

# ── 4. SST regression maps on PC1/PC2 ────────────────────────────────────────
print('Computing SST regression maps...')
lat_sst_m=(sst_lat>=-30)&(sst_lat<=65)
lat_sm=sst_lat[lat_sst_m]

nlat_s=lat_sm.shape[0]; nlon_s=len(sst_lon)
regr_sst_kj=np.full((nlat_s,nlon_s),np.nan)  # MAM SST vs PC1
corr_sst_kj=np.full((nlat_s,nlon_s),np.nan)
pval_sst_kj=np.full((nlat_s,nlon_s),np.nan)
regr_sst_ea=np.full((nlat_s,nlon_s),np.nan)  # DJF SST vs PC2
pval_sst_ea=np.full((nlat_s,nlon_s),np.nan)

for ii in range(nlat_s):
    for jj in range(nlon_s):
        # MAM SST vs PC1
        v=sst_mam_global[:,lat_sst_m,:][:,ii,jj]
        if np.sum(np.isfinite(v))<10: continue
        ok=np.isfinite(v)
        vdt=detrend(YEARS[ok],v[ok])
        r,p=stats.pearsonr(pc1[ok],vdt)
        sl,_,_,_,_=stats.linregress(pc1[ok],vdt)
        regr_sst_kj[ii,jj]=sl; corr_sst_kj[ii,jj]=r; pval_sst_kj[ii,jj]=p
        # DJF SST vs PC2
        v2=sst_djf_global[:,lat_sst_m,:][:,ii,jj]
        if np.sum(np.isfinite(v2))<10: continue
        ok2=np.isfinite(v2)
        vdt2=detrend(YEARS[ok2],v2[ok2])
        r2,p2=stats.pearsonr(pc2[ok2],vdt2)
        sl2,_,_,_,_=stats.linregress(pc2[ok2],vdt2)
        regr_sst_ea[ii,jj]=sl2; pval_sst_ea[ii,jj]=p2

sig_kj=(pval_sst_kj<0.05)
sig_ea=(pval_sst_ea<0.05)

# ── 5. LOYO (PC 기반) ──────────────────────────────────────────────────────────
print('LOYO...')
r_kj_hfd_loyo, p_kj_loyo, pred_kj = loyo(pc1, dt(hfd_kj))
r_ea_hfd_loyo, p_ea_loyo, pred_ea = loyo(pc2, dt(hfd_sec))

# in-sample r: SST → PC1/PC2
r_phil_is,p_phil_is=stats.pearsonr(phil_dt,pc1)
r_scs_is,p_scs_is=stats.pearsonr(scs_dt,pc2)

print(f'Phil SST(MAM)→PC1: r={r_phil_is:+.3f}{sig_label(p_phil_is)}')
print(f'SCS SST(DJF)→PC2:  r={r_scs_is:+.3f}{sig_label(p_scs_is)}')
print(f'PC1→KJ HFD LOYO:   r={r_kj_hfd_loyo:+.3f}{sig_label(p_kj_loyo)}')
print(f'PC2→SEC HFD LOYO:  r={r_ea_hfd_loyo:+.3f}{sig_label(p_ea_loyo)}')

C_E1='#2166AC'; C_E2='#B2182B'

# ── Figure ─────────────────────────────────────────────────────────────────────
fig=plt.figure(figsize=(17/2.54,12/2.54))
gs=gridspec.GridSpec(2,3,figure=fig,
                     top=0.94,bottom=0.08,left=0.08,right=0.98,
                     hspace=0.44,wspace=0.35)
MAP_EXT_G=[-180,180,-30,65]

# ── (a) MAM SST regression on Z200_KJ — global map ───────────────────────────
ax_a=fig.add_subplot(gs[0,0],projection=ccrs.Robinson(central_longitude=150))
ax_a.set_extent([-180,180,-30,65],crs=PROJ)
ax_a.add_feature(cfeature.LAND,facecolor='#e8e8e8',zorder=1)
ax_a.add_feature(cfeature.COASTLINE,linewidth=0.3,zorder=3)
lev_sst=np.arange(-0.6,0.61,0.06); lev_sst=lev_sst[lev_sst!=0]
cf_a=ax_a.contourf(sst_lon,lat_sm,regr_sst_kj,levels=lev_sst,
                    cmap=CMAP_DIV,extend='both',transform=PROJ,zorder=2)
# Stipple significant
lon2d,lat2d=np.meshgrid(sst_lon,lat_sm)
ax_a.scatter(lon2d[sig_kj],lat2d[sig_kj],s=0.25,c='k',transform=PROJ,
             zorder=4,alpha=0.4,linewidths=0)
# Phil box
ax_a.plot([120,150,150,120,120],[5,5,20,20,5],color=C_E1,lw=1.4,
           transform=PROJ,zorder=6,ls='--')
ax_a.text(135,22,'Phil Sea',color=C_E1,fontsize=6.5,fontweight='bold',
           transform=PROJ,ha='center',
           path_effects=[pe.withStroke(linewidth=1.5,foreground='white')])
cb_a=plt.colorbar(cf_a,ax=ax_a,orientation='horizontal',pad=0.04,
                   shrink=0.90,fraction=0.05,aspect=25)
cb_a.ax.tick_params(labelsize=5.5)
cb_a.set_label('K per σ — MAM SST regression',fontsize=5.8,labelpad=1)
cb_a.set_ticks([-0.6,-0.3,0,0.3,0.6])
ax_a.set_title('Pathway 1: MAM SST → Z200$_{KJ}$',fontsize=7.8,pad=3,
                color=C_E1,fontweight='bold')
ax_a.text(0.02,0.97,'(a)',transform=ax_a.transAxes,fontsize=8.5,fontweight='bold',va='top')

# ── (b) Phil SST vs Z200_KJ scatter ──────────────────────────────────────────
ax_b=fig.add_subplot(gs[0,1])
sc_b=ax_b.scatter(phil_dt,pc1,c=YEARS,cmap='RdBu_r',
                   vmin=YEARS.min(),vmax=YEARS.max(),s=20,
                   edgecolors='none',alpha=0.85,zorder=3)
m,b,_,_,_=stats.linregress(phil_dt,pc1)
xf=np.linspace(phil_dt.min(),phil_dt.max(),100)
ax_b.plot(xf,m*xf+b,color=C_E1,lw=1.2,zorder=4)
ax_b.axhline(0,color='k',lw=0.4,ls=':'); ax_b.axvline(0,color='k',lw=0.4,ls=':')
ax_b.text(0.05,0.93,f'r = {r_phil_is:+.3f}{sig_label(p_phil_is)}',
           transform=ax_b.transAxes,fontsize=7,va='top',color=C_E1,fontweight='bold')
ax_b.set_xlabel('Phil SST anomaly (MAM, K, det.)',fontsize=7)
ax_b.set_ylabel('Z200$_{KJ}$ (std)',fontsize=7)
ax_b.set_title('Phil SST → Z200$_{KJ}$',fontsize=7.8,pad=3,color=C_E1,fontweight='bold')
ax_b.text(0.03,0.97,'(b)',transform=ax_b.transAxes,fontsize=8.5,fontweight='bold',va='top')
plt.colorbar(sc_b,ax=ax_b,shrink=0.85,pad=0.02,label='Year').ax.tick_params(labelsize=5.5)
despine(ax_b)

# ── (c) Z200_KJ LOYO vs observed KJ HFD — time series ────────────────────────
ax_c=fig.add_subplot(gs[0,2])
hfd_kj_dt=dt(hfd_kj)
# Normalize both for overlay
kj_obs_z=(hfd_kj_dt-hfd_kj_dt.mean())/hfd_kj_dt.std()
kj_pred_z=(pred_kj-pred_kj[np.isfinite(pred_kj)].mean())/pred_kj[np.isfinite(pred_kj)].std()
ax_c.fill_between(YEARS,kj_obs_z,alpha=0.15,color=C_E1)
ax_c.plot(YEARS,kj_obs_z,color=C_E1,lw=1.0,alpha=0.9,label='Observed KJ HFD')
ax_c.plot(YEARS,kj_pred_z,color='#333',lw=0.9,ls='--',alpha=0.8,label='LOYO prediction')
ax_c.axhline(0,color='k',lw=0.4,ls=':')
ax_c.text(0.97,0.05,f'LOYO r = {r_kj_hfd_loyo:+.3f}{sig_label(p_kj_loyo)}',
           transform=ax_c.transAxes,fontsize=6.8,ha='right',color='#333')
ax_c.legend(fontsize=6,loc='upper left',handlelength=1.5,borderpad=0.3,ncol=1)
ax_c.set_xlim(1980,2025); ax_c.set_ylabel('Std. anomaly',fontsize=7)
ax_c.set_title('Z200$_{KJ}$ → KJ HFD (LOYO)',fontsize=7.8,pad=3,color=C_E1,fontweight='bold')
ax_c.text(0.03,0.97,'(c)',transform=ax_c.transAxes,fontsize=8.5,fontweight='bold',va='top')
despine(ax_c)

# ── (d) DJF SST regression on Z200_EA — global map ───────────────────────────
ax_d=fig.add_subplot(gs[1,0],projection=ccrs.Robinson(central_longitude=150))
ax_d.set_extent([-180,180,-30,65],crs=PROJ)
ax_d.add_feature(cfeature.LAND,facecolor='#e8e8e8',zorder=1)
ax_d.add_feature(cfeature.COASTLINE,linewidth=0.3,zorder=3)
cf_d=ax_d.contourf(sst_lon,lat_sm,regr_sst_ea,levels=lev_sst,
                    cmap=CMAP_DIV,extend='both',transform=PROJ,zorder=2)
ax_d.scatter(lon2d[sig_ea],lat2d[sig_ea],s=0.25,c='k',transform=PROJ,
             zorder=4,alpha=0.4,linewidths=0)
# SCS box
ax_d.plot([105,122,122,105,105],[5,5,25,25,5],color=C_E2,lw=1.4,
           transform=PROJ,zorder=6,ls='--')
ax_d.text(113.5,26,'SCS',color=C_E2,fontsize=6.5,fontweight='bold',
           transform=PROJ,ha='center',
           path_effects=[pe.withStroke(linewidth=1.5,foreground='white')])
cb_d=plt.colorbar(cf_d,ax=ax_d,orientation='horizontal',pad=0.04,
                   shrink=0.90,fraction=0.05,aspect=25)
cb_d.ax.tick_params(labelsize=5.5)
cb_d.set_label('K per σ — DJF SST regression',fontsize=5.8,labelpad=1)
cb_d.set_ticks([-0.6,-0.3,0,0.3,0.6])
ax_d.set_title('Pathway 2: DJF SST → Z200$_{EA}$',fontsize=7.8,pad=3,
                color=C_E2,fontweight='bold')
ax_d.text(0.02,0.97,'(d)',transform=ax_d.transAxes,fontsize=8.5,fontweight='bold',va='top')

# ── (e) SCS SST vs Z200_EA scatter ───────────────────────────────────────────
ax_e=fig.add_subplot(gs[1,1])
sc_e=ax_e.scatter(scs_dt,pc2,c=YEARS,cmap='RdBu_r',
                   vmin=YEARS.min(),vmax=YEARS.max(),s=20,
                   edgecolors='none',alpha=0.85,zorder=3)
m2,b2,_,_,_=stats.linregress(scs_dt,pc2)
xf2=np.linspace(scs_dt.min(),scs_dt.max(),100)
ax_e.plot(xf2,m2*xf2+b2,color=C_E2,lw=1.2,zorder=4)
ax_e.axhline(0,color='k',lw=0.4,ls=':'); ax_e.axvline(0,color='k',lw=0.4,ls=':')
ax_e.text(0.05,0.93,f'r = {r_scs_is:+.3f}{sig_label(p_scs_is)}',
           transform=ax_e.transAxes,fontsize=7,va='top',color=C_E2,fontweight='bold')
ax_e.set_xlabel('SCS SST anomaly (DJF, K, det.)',fontsize=7)
ax_e.set_ylabel('Z200$_{EA}$ (std)',fontsize=7)
ax_e.set_title('SCS SST → Z200$_{EA}$',fontsize=7.8,pad=3,color=C_E2,fontweight='bold')
ax_e.text(0.03,0.97,'(e)',transform=ax_e.transAxes,fontsize=8.5,fontweight='bold',va='top')
plt.colorbar(sc_e,ax=ax_e,shrink=0.85,pad=0.02,label='Year').ax.tick_params(labelsize=5.5)
despine(ax_e)

# ── (f) Z200_EA LOYO vs observed SEC HFD — time series ───────────────────────
ax_f=fig.add_subplot(gs[1,2])
hfd_sec_dt=dt(hfd_sec)
sec_obs_z=(hfd_sec_dt-hfd_sec_dt.mean())/hfd_sec_dt.std()
sec_pred_z=(pred_ea-pred_ea[np.isfinite(pred_ea)].mean())/pred_ea[np.isfinite(pred_ea)].std()
ax_f.fill_between(YEARS,sec_obs_z,alpha=0.15,color=C_E2)
ax_f.plot(YEARS,sec_obs_z,color=C_E2,lw=1.0,alpha=0.9,label='Observed SEC HFD')
ax_f.plot(YEARS,sec_pred_z,color='#333',lw=0.9,ls='--',alpha=0.8,label='LOYO prediction')
ax_f.axhline(0,color='k',lw=0.4,ls=':')
ax_f.text(0.97,0.05,f'LOYO r = {r_ea_hfd_loyo:+.3f}{sig_label(p_ea_loyo)}',
           transform=ax_f.transAxes,fontsize=6.8,ha='right',color='#333')
ax_f.legend(fontsize=6,loc='upper left',handlelength=1.5,borderpad=0.3,ncol=1)
ax_f.set_xlim(1980,2025); ax_f.set_ylabel('Std. anomaly',fontsize=7)
ax_f.set_title('Z200$_{EA}$ → SEC HFD (LOYO)',fontsize=7.8,pad=3,color=C_E2,fontweight='bold')
ax_f.text(0.03,0.97,'(f)',transform=ax_f.transAxes,fontsize=8.5,fontweight='bold',va='top')
despine(ax_f)

fig.suptitle('Seasonal SST precursors of flash drought via two upper-level anticyclonic pathways (JA, 1982–2023)',
             fontsize=8.2,fontweight='bold',y=0.98)

out=f'{OUT_DIR}/Fig4_SST_Predictors.png'
plt.savefig(out,dpi=450)
plt.savefig(out.replace('.png','.pdf'))
print(f'Saved: {out}')
plt.close()
