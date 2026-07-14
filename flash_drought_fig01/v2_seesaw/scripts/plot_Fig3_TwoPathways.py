"""
Fig3: Dual-Pathway Control of EA Flash Drought by Two Distinct Circulation Pathways
Layout: 3 rows × 2 cols (same column = same pathway)
Row 0: (a) Z200_KJ regression map + KJ HFD boxes  |  (b) Z200_EA regression map + SEC HFD box
Row 1: (c) Z200_KJ vs KJ HFD scatter (LOYO)    |  (d) Z200_EA vs SEC HFD scatter (LOYO)
Row 2: (e) Pathway 1 correlation bars           |  (f) Pathway 2 correlation bars
"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
from eofs.standard import Eof
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
                '/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/scripts')
from fig_style_refined import (apply_style, PROJ, CMAP_DIV, setup_map,
                                sig_label, despine, C_P1, C_P2)

BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
UWD_DIR = '/data1/ERA5/pressure_level/monthly_1.0/u_component_of_wind/dataset'
Z500_DIR= '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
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
    n=len(x); preds=np.full(n,np.nan)
    for i in range(n):
        idx=np.delete(np.arange(n),i)
        xi,yi=x[idx],y[idx]
        s,b,_,_,_=stats.linregress(xi,yi)
        preds[i]=s*x[i]+b
    r,p=stats.pearsonr(preds,y)
    return r, p

dt = lambda v: detrend(YEARS, v)

# ── Load HFD ───────────────────────────────────────────────────────────────────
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

hfd_sec = hfd_ja(20,35, 95,122)
hfd_jap = hfd_ja(30,45,130,145)
hfd_kor = hfd_ja(33,43,125,132)
hfd_kj  = 0.5*(hfd_jap+hfd_kor)
ds.close()

# ── Load Z200, U200, Z500 ──────────────────────────────────────────────────────
print('Loading Z200, U200, Z500...')
gph200_JA=[]; gph500_JA=[]; u200_JA=[]; lat_g=lon_g=None
for yr in YEARS:
    g2, g5, uu = [], [], []
    for mo in [7, 8]:
        dsg=xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z=dsg['z'].squeeze()
        if lat_g is None: lat_g=z.latitude.values; lon_g=z.longitude.values
        lv='level' if 'level' in z.dims else 'pressure_level'
        g2.append(z.sel({lv:200}).values/9.80665)
        g5.append(z.sel({lv:500}).values/9.80665); dsg.close()
        dsu=xr.open_dataset(f'{UWD_DIR}/ERA5m_{yr}{mo:02d}.nc')
        u=dsu['u'].squeeze(); lvu='level' if 'level' in u.dims else 'pressure_level'
        uu.append(u.sel({lvu:200}).values); dsu.close()
    gph200_JA.append(np.mean(g2,0))
    gph500_JA.append(np.mean(g5,0))
    u200_JA.append(np.mean(uu,0))
gph200_JA=np.array(gph200_JA); gph500_JA=np.array(gph500_JA); u200_JA=np.array(u200_JA)

# Box indices
z200kj=np.array([lwm(gph200_JA[i],lat_g,lon_g,36,50,116,136) for i in range(len(YEARS))])
z200ea=np.array([lwm(gph200_JA[i],lat_g,lon_g,24,36,111,131) for i in range(len(YEARS))])
zkj_s=dt(z200kj); zkj_s=zkj_s/zkj_s.std()
zea_s=dt(z200ea); zea_s=zea_s/zea_s.std()
lat_u40=(lat_g>=40)&(lat_g<=50); lat_u30=(lat_g>=30)&(lat_g<=40); lon_u=(lon_g>=120)&(lon_g<=150)
w40=np.cos(np.deg2rad(lat_g[lat_u40])); w30=np.cos(np.deg2rad(lat_g[lat_u30]))
eaji=np.array([np.average(u200_JA[i][lat_u40,:][:,lon_u].mean(1),weights=w40)-
               np.average(u200_JA[i][lat_u30,:][:,lon_u].mean(1),weights=w30)
               for i in range(len(YEARS))])
lat_m=(lat_g>=25)&(lat_g<=35); lon_e100=lon_g>=100
w_ze=np.cos(np.deg2rad(lat_g[lat_m]))
ze=np.full(len(YEARS),np.nan)
for i in range(len(YEARS)):
    sah_e,wnp_w=[],[]
    for li,li_idx in enumerate(np.where(lat_m)[0]):
        row=gph200_JA[i,li_idx,:]; v=np.where(row>=12480)[0]
        sah_e.append((lon_g[v[-1]] if len(v) else lon_g[0],w_ze[li]))
        row2=gph500_JA[i,li_idx,:].copy(); row2[~lon_e100]=0
        v2=np.where(row2>=5880)[0]
        wnp_w.append((lon_g[v2[0]] if len(v2) else lon_g[-1],w_ze[li]))
    ze[i]=np.average([a for a,_ in sah_e],weights=[b for _,b in sah_e])-\
           np.average([a for a,_ in wnp_w],weights=[b for _,b in wnp_w])
lat_jet_mask=(lat_g>=25)&(lat_g<=65); lat_jet_vals=lat_g[lat_jet_mask]; lon_jet=(lon_g>=120)&(lon_g<=150)
jetlat=[]
for i in range(len(YEARS)):
    u_z=u200_JA[i][lat_jet_mask,:][:,lon_jet].mean(axis=1)
    u_p=np.where(u_z>0,u_z,0.0); d_=u_p.sum()
    jetlat.append(np.sum(lat_jet_vals*u_p)/d_ if d_>0 else np.nan)
jetlat=np.array(jetlat)

# ── EOF (detrended) ────────────────────────────────────────────────────────────
print('Computing EOF (detrended)...')
lat_eof=(lat_g>=20)&(lat_g<=60); lon_eof=(lon_g>=80)&(lon_g<=160)
z200_eof_field=gph200_JA[:,lat_eof,:][:,:,lon_eof]
lat_e=lat_g[lat_eof]; lon_e_eof=lon_g[lon_eof]
nlat_e,nlon_e=len(lat_e),len(lon_e_eof)
z200_eof_dt=np.full_like(z200_eof_field,np.nan)
for ii in range(nlat_e):
    for jj in range(nlon_e):
        v=z200_eof_field[:,ii,jj]
        if np.all(np.isfinite(v)): z200_eof_dt[:,ii,jj]=detrend(YEARS,v)
z200_w=z200_eof_dt*np.sqrt(np.cos(np.deg2rad(lat_e)))[None,:,None]
nyr=len(YEARS); z200_flat=z200_w.reshape(nyr,-1); ok_eof=np.all(np.isfinite(z200_flat),0)
solver=Eof(z200_flat[:,ok_eof])
pcs=solver.pcs(npcs=4,pcscaling=1); var_frac=solver.varianceFraction(neigs=4)
pc1,pc2=pcs[:,0],pcs[:,1]
if stats.pearsonr(pc1,dt(z200kj))[0]<0: pc1=-pc1
if stats.pearsonr(pc2,dt(z200ea))[0]<0: pc2=-pc2

# ── EOF regression maps on full Z200 field ─────────────────────────────────────
print('Computing regression maps...')
lat_map=(lat_g>=12)&(lat_g<=68); lon_map=(lon_g>=70)&(lon_g<=165)
lat_m2=lat_g[lat_map]; lon_m2=lon_g[lon_map]
z200_map_field=gph200_JA[:,lat_map,:][:,:,lon_map]

regr_kj=np.full((lat_m2.shape[0],lon_m2.shape[0]),np.nan)
regr_ea=np.full((lat_m2.shape[0],lon_m2.shape[0]),np.nan)
for ii in range(lat_m2.shape[0]):
    for jj in range(lon_m2.shape[0]):
        v=z200_map_field[:,ii,jj]
        if np.all(np.isfinite(v)):
            vdt=detrend(YEARS,v)
            regr_kj[ii,jj]=np.polyfit(zkj_s,vdt,1)[0]
            regr_ea[ii,jj]=np.polyfit(zea_s,vdt,1)[0]

# ── LOYO ────────────────────────────────────────────────────────────────────────
print('LOYO...')
r_kj, p_kj = stats.pearsonr(dt(z200kj), dt(hfd_kj))
r_ea, p_ea = stats.pearsonr(dt(z200ea), dt(hfd_sec))
loyo_kj, p_loyo_kj = loyo(dt(z200kj), dt(hfd_kj))
loyo_ea, p_loyo_ea = loyo(dt(z200ea), dt(hfd_sec))
print(f'  r(Z200_KJ,KJ_HFD)={r_kj:+.3f}{sig_label(p_kj)}, LOYO={loyo_kj:+.3f}{sig_label(p_loyo_kj)}')
print(f'  r(Z200_EA,SEC_HFD)={r_ea:+.3f}{sig_label(p_ea)}, LOYO={loyo_ea:+.3f}{sig_label(p_loyo_ea)}')

# ── Figure: 3×2 layout ─────────────────────────────────────────────────────────
C_E1='#2166AC'; C_E2='#B2182B'
C_KJ='#1565C0'; C_SEC='#C62828'
cmap_yr=plt.cm.RdBu_r
norm_yr=mcolors.TwoSlopeNorm(vmin=YEARS.min(), vcenter=2002, vmax=YEARS.max())

fig=plt.figure(figsize=(13/2.54, 19/2.54))
gs=gridspec.GridSpec(3, 2, figure=fig,
                     top=0.95, bottom=0.05, left=0.09, right=0.97,
                     hspace=0.42, wspace=0.38)
MAP_EXTENT=[70, 165, 12, 68]

# ── (a) Z200_KJ regression map + KJ HFD boxes ────────────────────────────────────
ax_a=fig.add_subplot(gs[0,0], projection=ccrs.PlateCarree(central_longitude=120))
setup_map(ax_a, extent=MAP_EXTENT)
lev_r=np.arange(-60,61,10); lev_r=lev_r[lev_r!=0]
cf_a=ax_a.contourf(lon_m2,lat_m2,regr_kj, levels=lev_r, cmap=CMAP_DIV, extend='both',
                    transform=PROJ, zorder=2)
ax_a.contour(lon_m2,lat_m2,regr_kj, levels=[0], colors='k', linewidths=0.35,
              transform=PROJ, zorder=3)
# KJ HFD boxes
for (lo0,lo1,la0,la1) in [(130,145,30,45),(125,132,33,43)]:
    ax_a.plot([lo0,lo1,lo1,lo0,lo0],[la0,la0,la1,la1,la0],
               color=C_KJ, lw=1.1, transform=PROJ, zorder=6)
ax_a.text(0.97, 0.04, 'KJ boxes', color=C_KJ, fontsize=5.8, fontweight='bold',
           transform=ax_a.transAxes, ha='right', va='bottom',
           bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
cb_a=plt.colorbar(cf_a, ax=ax_a, orientation='horizontal', pad=0.04, shrink=0.95,
                  fraction=0.05, aspect=28)
cb_a.ax.tick_params(labelsize=5.5); cb_a.set_ticks([-60,-30,0,30,60])
cb_a.set_label('m per σ', fontsize=6.0, labelpad=1)
ax_a.set_title('Z200$_{KJ}$ regression  →  Korea–Japan',
                fontsize=7.5, pad=3, color=C_E1, fontweight='bold')
ax_a.text(0.03, 0.97, '(a)', transform=ax_a.transAxes,
          fontsize=8.5, fontweight='bold', va='top')

# ── (b) Z200_EA regression map + SEC HFD box ─────────────────────────────────────
ax_b=fig.add_subplot(gs[0,1], projection=ccrs.PlateCarree(central_longitude=120))
setup_map(ax_b, extent=MAP_EXTENT)
cf_b=ax_b.contourf(lon_m2,lat_m2,regr_ea, levels=lev_r, cmap=CMAP_DIV, extend='both',
                    transform=PROJ, zorder=2)
ax_b.contour(lon_m2,lat_m2,regr_ea, levels=[0], colors='k', linewidths=0.35,
              transform=PROJ, zorder=3)
ax_b.plot([95,122,122,95,95],[20,20,35,35,20], color=C_SEC, lw=1.1, transform=PROJ, zorder=6)
ax_b.text(0.97, 0.04, 'SEC box', color=C_SEC, fontsize=5.8, fontweight='bold',
           transform=ax_b.transAxes, ha='right', va='bottom',
           bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
cb_b=plt.colorbar(cf_b, ax=ax_b, orientation='horizontal', pad=0.04, shrink=0.95,
                  fraction=0.05, aspect=28)
cb_b.ax.tick_params(labelsize=5.5); cb_b.set_ticks([-60,-30,0,30,60])
cb_b.set_label('m per σ', fontsize=6.0, labelpad=1)
ax_b.set_title('Z200$_{EA}$ regression  →  SE China',
                fontsize=7.5, pad=3, color=C_E2, fontweight='bold')
ax_b.text(0.03, 0.97, '(b)', transform=ax_b.transAxes,
          fontsize=8.5, fontweight='bold', va='top')

# ── (c) Z200_KJ vs KJ HFD scatter ────────────────────────────────────────────
ax_c=fig.add_subplot(gs[1,0])
x_c=dt(z200kj); y_c=dt(hfd_kj)
sc_c=ax_c.scatter(x_c, y_c, c=YEARS, cmap=cmap_yr, norm=norm_yr,
                   s=20, edgecolors='none', alpha=0.88, zorder=3)
m,b,_,_,_=stats.linregress(x_c,y_c)
xfit=np.linspace(x_c.min(),x_c.max(),100)
ax_c.plot(xfit, m*xfit+b, color=C_E1, lw=1.3, zorder=4)
ax_c.axhline(0,color='k',lw=0.4,ls=':'); ax_c.axvline(0,color='k',lw=0.4,ls=':')
ax_c.text(0.04, 0.95,
           f'r = {r_kj:+.3f}{sig_label(p_kj)}\nLOYO = {loyo_kj:+.3f}{sig_label(p_loyo_kj)}',
           transform=ax_c.transAxes, fontsize=6.8, va='top', color='#222',
           bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#ccc', alpha=0.9))
ax_c.set_xlabel('Z200$_{KJ}$ anomaly (m, det.)', fontsize=7.2)
ax_c.set_ylabel('KJ HFD frequency (det.)', fontsize=7.2)
ax_c.set_title('Z200$_{KJ}$ → Korea–Japan HFD', fontsize=7.5, pad=2, color=C_E1, fontweight='bold')
ax_c.text(0.03, 0.97, '(c)', transform=ax_c.transAxes,
          fontsize=8.5, fontweight='bold', va='top')
cb_sc=plt.colorbar(sc_c, ax=ax_c, shrink=0.80, pad=0.02, aspect=22)
cb_sc.ax.tick_params(labelsize=5.5)
cb_sc.set_label('Year', fontsize=6.0)
despine(ax_c)

# ── (d) Z200_EA vs SEC HFD scatter ───────────────────────────────────────────
ax_d=fig.add_subplot(gs[1,1])
x_d=dt(z200ea); y_d=dt(hfd_sec)
sc_d=ax_d.scatter(x_d, y_d, c=YEARS, cmap=cmap_yr, norm=norm_yr,
                   s=20, edgecolors='none', alpha=0.88, zorder=3)
m2,b2,_,_,_=stats.linregress(x_d,y_d)
xfit2=np.linspace(x_d.min(),x_d.max(),100)
ax_d.plot(xfit2, m2*xfit2+b2, color=C_E2, lw=1.3, zorder=4)
ax_d.axhline(0,color='k',lw=0.4,ls=':'); ax_d.axvline(0,color='k',lw=0.4,ls=':')
ax_d.text(0.04, 0.95,
           f'r = {r_ea:+.3f}{sig_label(p_ea)}\nLOYO = {loyo_ea:+.3f}{sig_label(p_loyo_ea)}',
           transform=ax_d.transAxes, fontsize=6.8, va='top', color='#222',
           bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#ccc', alpha=0.9))
ax_d.set_xlabel('Z200$_{EA}$ anomaly (m, det.)', fontsize=7.2)
ax_d.set_ylabel('SEC HFD frequency (det.)', fontsize=7.2)
ax_d.set_title('Z200$_{EA}$ → SE China HFD', fontsize=7.5, pad=2, color=C_E2, fontweight='bold')
ax_d.text(0.03, 0.97, '(d)', transform=ax_d.transAxes,
          fontsize=8.5, fontweight='bold', va='top')
cb_sd=plt.colorbar(sc_d, ax=ax_d, shrink=0.80, pad=0.02, aspect=22)
cb_sd.ax.tick_params(labelsize=5.5)
cb_sd.set_label('Year', fontsize=6.0)
despine(ax_d)

# ── (e) Pathway 1 bars: drivers → KJ HFD ─────────────────────────────────────
ax_e=fig.add_subplot(gs[2,0])
jl_ok=np.isfinite(jetlat)
drivers_kj=[
    ('Z200$_{KJ}$', dt(z200kj), dt(hfd_kj),     '#2166AC', False),
    ('ZE',          dt(ze),     dt(hfd_kj),       '#5A9F58', True),
    ('EAJI',        dt(eaji),   dt(hfd_kj),       '#888888', True),
    ('JetLat',  dt(jetlat[jl_ok]), dt(hfd_kj)[jl_ok], '#AA6600', True),
]
xs_e=np.arange(len(drivers_kj))
for xi,(nm,x_,y_,c,is_med) in enumerate(drivers_kj):
    r,p=stats.pearsonr(x_,y_)
    hatch='////' if is_med else None
    ax_e.bar(xi, r, color=c, alpha=0.82, edgecolor='#333', lw=0.5,
              width=0.62, zorder=3, hatch=hatch)
    s=sig_label(p)
    yoff=0.03 if r>=0 else -0.05
    ax_e.text(xi, r+yoff, s if s!='n.s.' else 'n.s.',
               ha='center', va='bottom', fontsize=7.0,
               color=c if s!='n.s.' else '#888',
               fontweight='bold' if s!='n.s.' else 'normal')
ax_e.axhline(0,color='k',lw=0.5,zorder=2)
ax_e.set_xticks(xs_e); ax_e.set_xticklabels([d[0] for d in drivers_kj], fontsize=7.2)
ax_e.set_ylabel('Pearson r (detrended)', fontsize=7.5)
ax_e.set_ylim(-0.25, 0.85)
ax_e.set_title('Korea–Japan HFD drivers', fontsize=7.5, pad=2, color=C_E1, fontweight='bold')
ax_e.text(0.97, 0.05, '/// = mediator', transform=ax_e.transAxes,
           fontsize=6.0, color='#777', ha='right')
ax_e.text(0.04, 0.97, '(e)', transform=ax_e.transAxes,
          fontsize=8.5, fontweight='bold', va='top')
despine(ax_e)

# ── (f) Pathway 2 bars: drivers → SEC HFD ────────────────────────────────────
ax_f=fig.add_subplot(gs[2,1])
drivers_sec=[
    ('Z200$_{EA}$', dt(z200ea), dt(hfd_sec),     '#B2182B', False),
    ('ZE',          dt(ze),     dt(hfd_sec),       '#5A9F58', True),
    ('EAJI',        dt(eaji),   dt(hfd_sec),       '#888888', True),
    ('JetLat',  dt(jetlat[jl_ok]), dt(hfd_sec)[jl_ok], '#AA6600', True),
]
xs_f=np.arange(len(drivers_sec))
for xi,(nm,x_,y_,c,is_med) in enumerate(drivers_sec):
    r,p=stats.pearsonr(x_,y_)
    hatch='////' if is_med else None
    ax_f.bar(xi, r, color=c, alpha=0.82, edgecolor='#333', lw=0.5,
              width=0.62, zorder=3, hatch=hatch)
    s=sig_label(p)
    yoff=0.03 if r>=0 else -0.05
    ax_f.text(xi, r+yoff, s if s!='n.s.' else 'n.s.',
               ha='center', va='bottom', fontsize=7.0,
               color=c if s!='n.s.' else '#888',
               fontweight='bold' if s!='n.s.' else 'normal')
ax_f.axhline(0,color='k',lw=0.5,zorder=2)
ax_f.set_xticks(xs_f); ax_f.set_xticklabels([d[0] for d in drivers_sec], fontsize=7.2)
ax_f.set_ylabel('Pearson r (detrended)', fontsize=7.5)
ax_f.set_ylim(-0.25, 0.85)
ax_f.set_title('SE China HFD drivers', fontsize=7.5, pad=2, color=C_E2, fontweight='bold')
ax_f.text(0.97, 0.05, '/// = mediator', transform=ax_f.transAxes,
           fontsize=6.0, color='#777', ha='right')
ax_f.text(0.04, 0.97, '(f)', transform=ax_f.transAxes,
          fontsize=8.5, fontweight='bold', va='top')
despine(ax_f)

fig.suptitle('Dual-pathway control of East Asian flash drought by two distinct circulation pathways  (JA, 1982–2023)',
             fontsize=7.8, fontweight='bold', y=0.98)

out=f'{OUT_DIR}/Fig3_TwoPathways.png'
plt.savefig(out, dpi=450, bbox_inches='tight')
plt.savefig(out.replace('.png','.pdf'), bbox_inches='tight')
print(f'Saved: {out}')
plt.close()
