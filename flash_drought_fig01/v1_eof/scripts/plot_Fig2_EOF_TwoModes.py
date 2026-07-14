"""
Fig2: Two Independent EOF Modes of East Asian Upper-Level Z200 (detrended)
Layout: 2×3
(a) Eigenvalue spectrum + North's rule
(b) EOF1 regression map
(c) EOF2 regression map
(d) PC1 + Z200_KJ time series
(e) PC2 + Z200_EA time series
(f) Correlation bar: key indices vs PC1 / PC2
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
import matplotlib.ticker as mticker
import matplotlib.patheffects as pe
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
                '/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/scripts')
from fig_style_refined import (apply_style, PROJ, CMAP_DIV, setup_map,
                                sig_label, despine, C_P1, C_P2)

BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
UWD_DIR = '/data1/ERA5/pressure_level/monthly_1.0/u_component_of_wind/dataset'
HFD_NC  = f'{BASE}/002.Percentile/004.Qing_relax/HFD_ERA5-land_RootSM_19822023.nc'
OUT_DIR = f'{BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY'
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

# ── Load data ──────────────────────────────────────────────────────────────────
print('Loading Z200 and U200...')
gph200_JA=[]; u200_JA=[]; lat_g=lon_g=None
for yr in YEARS:
    g2, uu = [], []
    for mo in [7, 8]:
        dsg = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z = dsg['z'].squeeze()
        if lat_g is None: lat_g=z.latitude.values; lon_g=z.longitude.values
        lv = 'level' if 'level' in z.dims else 'pressure_level'
        g2.append(z.sel({lv:200}).values/9.80665); dsg.close()
        dsu = xr.open_dataset(f'{UWD_DIR}/ERA5m_{yr}{mo:02d}.nc')
        u = dsu['u'].squeeze(); lvu='level' if 'level' in u.dims else 'pressure_level'
        uu.append(u.sel({lvu:200}).values); dsu.close()
    gph200_JA.append(np.mean(g2,0)); u200_JA.append(np.mean(uu,0))
gph200_JA=np.array(gph200_JA); u200_JA=np.array(u200_JA)

# Box indices
z200kj = np.array([lwm(gph200_JA[i],lat_g,lon_g,35,50,120,145) for i in range(len(YEARS))])
z200ea = np.array([lwm(gph200_JA[i],lat_g,lon_g,30,40,100,120) for i in range(len(YEARS))])
lat_u40=(lat_g>=40)&(lat_g<=50); lat_u30=(lat_g>=30)&(lat_g<=40); lon_u=(lon_g>=120)&(lon_g<=150)
w40=np.cos(np.deg2rad(lat_g[lat_u40])); w30=np.cos(np.deg2rad(lat_g[lat_u30]))
eaji = np.array([np.average(u200_JA[i][lat_u40,:][:,lon_u].mean(1),weights=w40)-
                 np.average(u200_JA[i][lat_u30,:][:,lon_u].mean(1),weights=w30)
                 for i in range(len(YEARS))])
lat_jet_mask=(lat_g>=25)&(lat_g<=65); lat_jet_vals=lat_g[lat_jet_mask]; lon_jet=(lon_g>=120)&(lon_g<=150)
jetlat=[]
for i in range(len(YEARS)):
    u_z=u200_JA[i][lat_jet_mask,:][:,lon_jet].mean(axis=1)
    u_p=np.where(u_z>0,u_z,0.0); d=u_p.sum()
    jetlat.append(np.sum(lat_jet_vals*u_p)/d if d>0 else np.nan)
jetlat=np.array(jetlat)

# ── EOF (detrended) ────────────────────────────────────────────────────────────
print('Computing EOF (detrended)...')
lat_eof=(lat_g>=20)&(lat_g<=60); lon_eof=(lon_g>=80)&(lon_g<=160)
z200_field=gph200_JA[:,lat_eof,:][:,:,lon_eof]
lat_e=lat_g[lat_eof]; lon_e=lon_g[lon_eof]
nlat_e, nlon_e = len(lat_e), len(lon_e)
z200_dt=np.full_like(z200_field,np.nan)
for ii in range(nlat_e):
    for jj in range(nlon_e):
        v=z200_field[:,ii,jj]
        if np.all(np.isfinite(v)): z200_dt[:,ii,jj]=detrend(YEARS,v)
z200_w=z200_dt*np.sqrt(np.cos(np.deg2rad(lat_e)))[None,:,None]
nyr=len(YEARS)
z200_flat=z200_w.reshape(nyr,-1); ok=np.all(np.isfinite(z200_flat),0)
solver=Eof(z200_flat[:,ok])
NEOFS=6
pcs=solver.pcs(npcs=NEOFS,pcscaling=1)
var_frac=solver.varianceFraction(neigs=NEOFS)
eigenvalues=solver.eigenvalues(neigs=NEOFS)
pc1,pc2=pcs[:,0],pcs[:,1]
dt=lambda v: detrend(YEARS,v)
if stats.pearsonr(pc1,dt(z200kj))[0]<0: pc1=-pc1
if stats.pearsonr(pc2,dt(z200ea))[0]<0: pc2=-pc2

# Regression maps (m per std-PC)
eof1_map=np.full((nlat_e,nlon_e),np.nan)
eof2_map=np.full((nlat_e,nlon_e),np.nan)
for ii in range(nlat_e):
    for jj in range(nlon_e):
        v=z200_dt[:,ii,jj]
        if np.all(np.isfinite(v)):
            eof1_map[ii,jj]=np.polyfit(pc1,v,1)[0]
            eof2_map[ii,jj]=np.polyfit(pc2,v,1)[0]

# North's Rule
N=len(YEARS)
delta_lambda=eigenvalues*np.sqrt(2.0/N)
gap12=eigenvalues[0]-eigenvalues[1]
ratio=gap12/delta_lambda[0]

# ── Figure setup ───────────────────────────────────────────────────────────────
C_E1='#2166AC'; C_E2='#B2182B'
ALPHA_TS=0.80; LW_TS=0.9

fig = plt.figure(figsize=(18/2.54, 14/2.54))
gs = gridspec.GridSpec(2, 2, figure=fig,
                       top=0.92, bottom=0.10, left=0.07, right=0.97,
                       hspace=0.52, wspace=0.30)
MAP_EXTENT=[78,162,15,65]

# ── (a) EOF1 regression map ────────────────────────────────────────────────────
ax_a = fig.add_subplot(gs[0,0], projection=ccrs.PlateCarree(central_longitude=120))
setup_map(ax_a, extent=MAP_EXTENT)
lev=np.arange(-60,61,10); lev=lev[lev!=0]
cf=ax_a.contourf(lon_e,lat_e,eof1_map, levels=lev, cmap=CMAP_DIV, extend='both',
                  transform=PROJ, zorder=2)
ax_a.contour(lon_e,lat_e,eof1_map, levels=[0], colors='k', linewidths=0.4,
              transform=PROJ, zorder=3)
cb=plt.colorbar(cf, ax=ax_a, orientation='horizontal', pad=0.05, shrink=0.95,
                fraction=0.05, aspect=28)
cb.ax.tick_params(labelsize=5.8); cb.set_ticks([-60,-30,0,30,60])
cb.set_label('m per std(PC1)', fontsize=6.2, labelpad=1)
ax_a.plot([120,145,145,120,120],[35,35,50,50,35], color='#B2182B', lw=1.4,
           transform=PROJ, zorder=6, linestyle='--')
ax_a.text(157, 42, 'KJ\nbox', color='#B2182B', fontsize=5.8, fontweight='bold',
           transform=PROJ, ha='left', va='center',
           path_effects=[pe.withStroke(linewidth=1.5, foreground='white')])
ax_a.set_title(f'EOF1  ({var_frac[0]*100:.1f}%)', fontsize=8.2, pad=2,
                color=C_E1, fontweight='bold')
ax_a.text(0.03, 0.97, '(a)', transform=ax_a.transAxes,
          fontsize=8.5, fontweight='bold', va='top')

# ── (b) EOF2 regression map ────────────────────────────────────────────────────
ax_b = fig.add_subplot(gs[0,1], projection=ccrs.PlateCarree(central_longitude=120))
setup_map(ax_b, extent=MAP_EXTENT)
cf2=ax_b.contourf(lon_e,lat_e,eof2_map, levels=lev, cmap=CMAP_DIV, extend='both',
                   transform=PROJ, zorder=2)
ax_b.contour(lon_e,lat_e,eof2_map, levels=[0], colors='k', linewidths=0.4,
              transform=PROJ, zorder=3)
cb2=plt.colorbar(cf2, ax=ax_b, orientation='horizontal', pad=0.05, shrink=0.95,
                 fraction=0.05, aspect=28)
cb2.ax.tick_params(labelsize=5.8); cb2.set_ticks([-60,-30,0,30,60])
cb2.set_label('m per std(PC2)', fontsize=6.2, labelpad=1)
ax_b.plot([100,120,120,100,100],[30,30,40,40,30], color='#2166AC', lw=1.4,
           transform=PROJ, zorder=6, linestyle='--')
ax_b.text(121, 35, 'EA\nbox', color='#2166AC', fontsize=5.8, fontweight='bold',
           transform=PROJ, ha='left', va='center',
           path_effects=[pe.withStroke(linewidth=1.5, foreground='white')])
ax_b.set_title(f'EOF2  ({var_frac[1]*100:.1f}%)', fontsize=8.2, pad=2,
                color=C_E2, fontweight='bold')
ax_b.text(0.03, 0.97, '(b)', transform=ax_b.transAxes,
          fontsize=8.5, fontweight='bold', va='top')

# ── (c) PC1 + Z200_KJ time series ─────────────────────────────────────────────
ax_c = fig.add_subplot(gs[1,0])
z200kj_z = (dt(z200kj)-dt(z200kj).mean())/dt(z200kj).std()
ax_c.fill_between(YEARS, pc1, alpha=0.15, color=C_E1)
l1,=ax_c.plot(YEARS, pc1, color=C_E1, lw=LW_TS, alpha=ALPHA_TS)
l2,=ax_c.plot(YEARS, z200kj_z, color='#444', lw=LW_TS*0.9, alpha=0.75, ls='--')
r,p=stats.pearsonr(pc1,dt(z200kj))
ax_c.legend([l1,l2],['PC1',r'Z200$_{KJ}$ (z)'],
            fontsize=6.2, loc='lower left', ncol=1,
            handlelength=1.4, borderpad=0.3, framealpha=0.85)
ax_c.text(0.97, 0.05, f'r = {r:+.3f}{sig_label(p)}',
           transform=ax_c.transAxes, fontsize=7, ha='right', va='bottom', color='#333')
ax_c.axhline(0, color='k', lw=0.4, ls=':')
ax_c.set_xlim(1981, 2024); ax_c.set_ylim(-3.2, 3.2)
ax_c.set_ylabel('Std. anomaly', fontsize=7.5)
ax_c.set_title('PC1 vs Z200$_{KJ}$', fontsize=7.8, color=C_E1, pad=2, fontweight='bold')
ax_c.text(0.04, 0.97, '(c)', transform=ax_c.transAxes,
          fontsize=8.5, fontweight='bold', va='top')
despine(ax_c)

# ── (d) PC2 + Z200_EA time series ─────────────────────────────────────────────
ax_d = fig.add_subplot(gs[1,1])
z200ea_z = (dt(z200ea)-dt(z200ea).mean())/dt(z200ea).std()
ax_d.fill_between(YEARS, pc2, alpha=0.15, color=C_E2)
l3,=ax_d.plot(YEARS, pc2, color=C_E2, lw=LW_TS, alpha=ALPHA_TS)
l4,=ax_d.plot(YEARS, z200ea_z, color='#444', lw=LW_TS*0.9, alpha=0.75, ls='--')
r2,p2=stats.pearsonr(pc2,dt(z200ea))
ax_d.legend([l3,l4],['PC2',r'Z200$_{EA}$ (z)'],
            fontsize=6.2, loc='lower left', ncol=1,
            handlelength=1.4, borderpad=0.3, framealpha=0.85)
ax_d.text(0.97, 0.05, f'r = {r2:+.3f}{sig_label(p2)}',
           transform=ax_d.transAxes, fontsize=7, ha='right', va='bottom', color='#333')
ax_d.axhline(0, color='k', lw=0.4, ls=':')
ax_d.set_xlim(1981, 2024); ax_d.set_ylim(-3.2, 3.2)
ax_d.set_title('PC2 vs Z200$_{EA}$', fontsize=7.8, color=C_E2, pad=2, fontweight='bold')
ax_d.text(0.04, 0.97, '(d)', transform=ax_d.transAxes,
          fontsize=8.5, fontweight='bold', va='top')
despine(ax_d)

fig.suptitle('Two independent upper-level anticyclonic modes over East Asia  (JA Z200, detrended, 1982–2023)',
             fontsize=8.2, fontweight='bold', y=0.97)

out = f'{OUT_DIR}/Fig2_EOF_TwoModes.png'
plt.savefig(out, dpi=450, bbox_inches='tight')
plt.savefig(out.replace('.png','.pdf'), bbox_inches='tight')
print(f'Saved: {out}')
plt.close()
