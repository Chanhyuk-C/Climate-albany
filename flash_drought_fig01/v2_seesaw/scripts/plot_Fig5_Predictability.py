"""
Fig5: Predictability Ceiling of Flash Drought — Statistical Model vs SEAS5

Layout: 1 row × 3 cols
(a) Skill comparison bar chart: KJ HFD (Pathway 1)
(b) Skill comparison bar chart: SEC HFD (Pathway 2)
(c) LOYO time series — both pathways overlay for visual summary

Skill metrics shown:
  - Concurrent LOYO (statistical ceiling): r(Z200 → HFD, LOYO, 1982-2023)
  - SEAS5 circulation skill: r(SEAS5_Z200 → ERA5_Z200, 1993-2016)
  - SEAS5 direct HFD skill: r(SEAS5_Z200 → HFD, 1993-2016)
"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np
import xarray as xr
import pandas as pd
from scipy import stats
from eofs.standard import Eof
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
                '/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/scripts')
from fig_style_refined import apply_style, sig_label, despine

BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
HFD_NC  = f'{BASE}/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc'
S5_DIR  = '/data1/C3S/monthly_pl/ECMWF/geopotential/200hPa'
# file pattern: C3S_MON_ECMWF_SEAS5_i{yr}05_t{yr}{07/08}_geopotential_200hPa.nc
OUT_DIR = f'{BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/v2_seesaw'

YEARS_FULL = np.arange(1982, 2024)
YEARS_S5   = np.arange(1993, 2017)   # SEAS5 hindcast period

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
        m=np.ones(n,bool); m[i]=False
        sl,ic=np.polyfit(x[m],y[m],1); pred[i]=sl*x[i]+ic
    ok=np.isfinite(pred)&np.isfinite(y)
    r,p=stats.pearsonr(pred[ok],y[ok])
    return r,p,pred

def sig95(n):
    from scipy.stats import t as tdist
    tc=tdist.ppf(0.975,df=n-2)
    return np.sqrt(tc**2/(tc**2+n-2))

# ── 1. Load HFD ─────────────────────────────────────────────────────────────
print('Loading HFD...')
ds=xr.open_dataset(HFD_NC); freq=ds['HFD']
lat_h=ds['lat'].values; lon_h=ds['lon'].values
lon360=np.where(lon_h<0,lon_h+360,lon_h)
times=pd.DatetimeIndex(ds['time'].values); yrs_h=times.year; mos_h=times.month

def hfd_ja(la_s,la_n,lo_w,lo_e):
    lm=(lat_h>=la_s)&(lat_h<=la_n); om=(lon360>=lo_w)&(lon360<=lo_e)
    w=np.cos(np.deg2rad(lat_h[lm])); out=[]
    for yr in YEARS_FULL:
        mask=(yrs_h==yr)&((mos_h==7)|(mos_h==8))
        arr=freq.isel(time=mask).values; sub=arr[:,lm,:][:,:,om].astype(float)
        wt=np.broadcast_to(w[None,:,None],sub.shape).copy(); wt[np.isnan(sub)]=0.0
        tw=float(wt.sum()); out.append(float(np.nansum(sub*wt)/tw) if tw>0 else np.nan)
    return np.array(out)

hfd_sec_full=hfd_ja(20,35,95,122)
hfd_kj_full=(hfd_ja(30,45,130,145)+hfd_ja(33,43,125,132))/2
ds.close()

# ── 2. Load ERA5 Z200 ────────────────────────────────────────────────────────
print('Loading ERA5 Z200...')
gph200_JA=[]; lat_g=lon_g=None
for yr in YEARS_FULL:
    g2=[]
    for mo in [7,8]:
        dsg=xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z=dsg['z'].squeeze()
        if lat_g is None: lat_g=z.latitude.values; lon_g=z.longitude.values
        lv='level' if 'level' in z.dims else 'pressure_level'
        g2.append(z.sel({lv:200}).values/9.80665); dsg.close()
    gph200_JA.append(np.mean(g2,0))
gph200_JA=np.array(gph200_JA)

z200kj_full=np.array([lwm(gph200_JA[i],lat_g,lon_g,36,50,116,136) for i in range(len(YEARS_FULL))])
z200ea_full=np.array([lwm(gph200_JA[i],lat_g,lon_g,24,36,111,131) for i in range(len(YEARS_FULL))])

hfd_kj_dt=detrend(YEARS_FULL,hfd_kj_full)
hfd_sec_dt=detrend(YEARS_FULL,hfd_sec_full)

# ── EOF (PC1, PC2) ─────────────────────────────────────────────────────────
print('Computing EOF...')
lat_eof=(lat_g>=20)&(lat_g<=60); lon_eof=(lat_g>=80)&(lat_g<=160)
# 위경도 마스크 수정
lat_eof_m=(lat_g>=20)&(lat_g<=60); lon_eof_m=(lon_g>=80)&(lon_g<=160)
z200_eof_field=gph200_JA[:,lat_eof_m,:][:,:,lon_eof_m]
lat_e=lat_g[lat_eof_m]; lon_e=lon_g[lon_eof_m]
nlat_e,nlon_e=len(lat_e),len(lon_e)
z200_eof_dt=np.full_like(z200_eof_field,np.nan)
for ii in range(nlat_e):
    for jj in range(nlon_e):
        v=z200_eof_field[:,ii,jj]
        if np.all(np.isfinite(v)): z200_eof_dt[:,ii,jj]=detrend(YEARS_FULL,v)
z200_w=z200_eof_dt*np.sqrt(np.cos(np.deg2rad(lat_e)))[None,:,None]
nyr=len(YEARS_FULL); z200_flat=z200_w.reshape(nyr,-1); ok_eof=np.all(np.isfinite(z200_flat),0)
solver=Eof(z200_flat[:,ok_eof])
pcs=solver.pcs(npcs=4,pcscaling=1)
# EOF 패턴 저장 (SEAS5 투영용): covariance map
eofs_raw=solver.eofsAsCovariance(neofs=4)   # (4, n_valid_grid)
pc1,pc2=pcs[:,0],pcs[:,1]
if stats.pearsonr(pc1,detrend(YEARS_FULL,z200kj_full))[0]<0:
    pc1=-pc1; eofs_raw[0,:]=-eofs_raw[0,:]
if stats.pearsonr(pc2,detrend(YEARS_FULL,z200ea_full))[0]<0:
    pc2=-pc2; eofs_raw[1,:]=-eofs_raw[1,:]
# --- override with PHYSICAL box indices (no EOF) ---
pc1=detrend(YEARS_FULL,z200kj_full); pc1=pc1/pc1.std()
pc2=detrend(YEARS_FULL,z200ea_full); pc2=pc2/pc2.std()
# EOF 패턴 (정규화): unit-variance projection vector
# solver의 weights 포함 패턴 → grid 크기로 나누어 투영 벡터 만들기
# 간단하게: 각 PC와 weighted Z200_field의 회귀로 구한 패턴을 투영에 사용
# → solver.eofs()는 sqrt(cos(lat)) 가중 공간에서의 EOF 패턴
eofs_weighted=solver.eofs(neofs=4)  # (4, n_valid_grid), weighted EOF vectors

# ── 3. LOYO — PC1/PC2 기반 ceiling ─────────────────────────────────────────
print('Computing LOYO ceiling (PC-based)...')
r_loyo_kj, p_loyo_kj, pred_kj_full = loyo(pc1, hfd_kj_dt)
r_loyo_sec, p_loyo_sec, pred_sec_full = loyo(pc2, hfd_sec_dt)

# ── 4. Load SEAS5 Z200 hindcast (May init, JA target ensemble mean) ──────────
print('Loading SEAS5...')
# File: C3S_MON_ECMWF_SEAS5_i{yr}05_t{yr}{mo}_geopotential_200hPa.nc
s5_z200kj=[]; s5_z200ea=[]; lat_s5=lon_s5=None
missing_s5=[]
for yr in YEARS_S5:
    try:
        slices=[]
        for mo in [7,8]:
            fn=f'{S5_DIR}/C3S_MON_ECMWF_SEAS5_i{yr}05_t{yr}{mo:02d}_geopotential_200hPa.nc'
            ds_s5=xr.open_dataset(fn)
            # ensemble mean → squeeze remaining dims
            zs=ds_s5['z'].mean('number').squeeze()
            if lat_s5 is None:
                lat_s5=ds_s5['latitude'].values if 'latitude' in ds_s5.coords else ds_s5['lat'].values
                lon_s5=ds_s5['longitude'].values if 'longitude' in ds_s5.coords else ds_s5['lon'].values
            zv=zs.values/9.80665  # m²/s² → m
            slices.append(zv); ds_s5.close()
        zv_ja=np.mean(slices,axis=0)
        s5_z200kj.append(lwm(zv_ja,lat_s5,lon_s5,36,50,116,136))
        s5_z200ea.append(lwm(zv_ja,lat_s5,lon_s5,24,36,111,131))
    except Exception as e:
        missing_s5.append(yr)
        s5_z200kj.append(np.nan); s5_z200ea.append(np.nan)

s5_z200kj=np.array(s5_z200kj); s5_z200ea=np.array(s5_z200ea)
print(f'  SEAS5 loaded: {(~np.isnan(s5_z200kj)).sum()}/{len(YEARS_S5)} years')
if len(missing_s5)>0:
    print(f'  Missing: {missing_s5}')

# ── 5. SEAS5 skill — SEAS5 Z200을 ERA5 EOF 패턴에 투영해 SEAS5 PC1/PC2 추출 ──
idx_s5=[np.where(YEARS_FULL==yr)[0][0] for yr in YEARS_S5]
pc1_s5p=pc1[idx_s5]; pc2_s5p=pc2[idx_s5]
hfd_kj_s5p=hfd_kj_dt[idx_s5]; hfd_sec_s5p=hfd_sec_dt[idx_s5]

# SEAS5 Z200을 ERA5 EOF에 투영
# weights: sqrt(cos(lat)) 적용 후 eofs_weighted와 내적
s5_pc1=np.full(len(YEARS_S5),np.nan)
s5_pc2=np.full(len(YEARS_S5),np.nan)
for ti,yr in enumerate(YEARS_S5):
    if np.isnan(s5_z200kj[ti]): continue
    # SEAS5 JA Z200 ensemble mean (lat_s5 × lon_s5)
    slices_s5=[]
    try:
        for mo in [7,8]:
            fn=f'{S5_DIR}/C3S_MON_ECMWF_SEAS5_i{yr}05_t{yr}{mo:02d}_geopotential_200hPa.nc'
            ds_s5=xr.open_dataset(fn)
            zs=ds_s5['z'].mean('number').squeeze().values/9.80665
            slices_s5.append(zs); ds_s5.close()
        zv_ja=np.mean(slices_s5,axis=0)  # (lat_s5, lon_s5)
        # detrend 없이 그냥 anomaly (full mean 빼기) → 여기서는 ERA5 패턴 투영
        # lat/lon을 ERA5 eof 격자로 보간
        from scipy.interpolate import RegularGridInterpolator
        interp1=RegularGridInterpolator((lat_s5[::-1],lon_s5), zv_ja[::-1,:],
                                         method='linear', bounds_error=False, fill_value=np.nan)
        pts=np.array([[la,lo] for la in lat_e for lo in lon_e])
        zv_interp=interp1(pts).reshape(len(lat_e),len(lon_e))
        zv_dt=detrend(np.arange(len(YEARS_FULL)), np.zeros(len(YEARS_FULL)))  # placeholder
        # 단순히 weighted projection
        zv_w=(zv_interp*np.sqrt(np.cos(np.deg2rad(lat_e)))[:,None]).reshape(-1)
        s5_pc1[ti]=np.dot(zv_w[ok_eof],eofs_weighted[0,:])
        s5_pc2[ti]=np.dot(zv_w[ok_eof],eofs_weighted[1,:])
    except Exception as e:
        pass

# --- SEAS5 pathway index = box-mean Z200 (no EOF projection) ---
s5_pc1=s5_z200kj.copy(); s5_pc2=s5_z200ea.copy()
ok_kj=np.isfinite(s5_pc1); ok_ea=np.isfinite(s5_pc2)

# SEAS5 PC1 skill vs ERA5 PC1
if ok_kj.sum()>5:
    s5pc1_dt=detrend(YEARS_S5[ok_kj],s5_pc1[ok_kj])
    r_s5_kj_circ,p_s5_kj_circ=stats.pearsonr(s5pc1_dt,pc1_s5p[ok_kj])
    r_s5_kj_hfd,p_s5_kj_hfd=stats.pearsonr(s5pc1_dt,hfd_kj_s5p[ok_kj])
else:
    r_s5_kj_circ=r_s5_kj_hfd=np.nan; p_s5_kj_circ=p_s5_kj_hfd=1.0

if ok_ea.sum()>5:
    s5pc2_dt=detrend(YEARS_S5[ok_ea],s5_pc2[ok_ea])
    r_s5_ea_circ,p_s5_ea_circ=stats.pearsonr(s5pc2_dt,pc2_s5p[ok_ea])
    r_s5_ea_hfd,p_s5_ea_hfd=stats.pearsonr(s5pc2_dt,hfd_sec_s5p[ok_ea])
else:
    r_s5_ea_circ=r_s5_ea_hfd=np.nan; p_s5_ea_circ=p_s5_ea_hfd=1.0

# LOYO for SEAS5 sub-period
r_loyo_kj_sp,p_loyo_kj_sp,_=loyo(pc1_s5p,hfd_kj_s5p)
r_loyo_sec_sp,p_loyo_sec_sp,_=loyo(pc2_s5p,hfd_sec_s5p)

n_full=len(YEARS_FULL); n_sp=int(ok_kj.sum()) if ok_kj.sum()>0 else 24
sig_full=sig95(n_full); sig_sp=sig95(n_sp if n_sp>5 else 24)

print(f'\nKJ Pathway (PC1):')
print(f'  LOYO ceiling (full):      r={r_loyo_kj:+.3f}{sig_label(p_loyo_kj)}')
print(f'  LOYO ceiling (S5 period): r={r_loyo_kj_sp:+.3f}{sig_label(p_loyo_kj_sp)}')
print(f'  SEAS5 PC1 skill:          r={r_s5_kj_circ:+.3f}{sig_label(p_s5_kj_circ)}')
print(f'  SEAS5 PC1→KJ HFD:         r={r_s5_kj_hfd:+.3f}{sig_label(p_s5_kj_hfd)}')
print(f'\nSEC Pathway (PC2):')
print(f'  LOYO ceiling (full):      r={r_loyo_sec:+.3f}{sig_label(p_loyo_sec)}')
print(f'  LOYO ceiling (S5 period): r={r_loyo_sec_sp:+.3f}{sig_label(p_loyo_sec_sp)}')
print(f'  SEAS5 PC2 skill:          r={r_s5_ea_circ:+.3f}{sig_label(p_s5_ea_circ)}')
print(f'  SEAS5 PC2→SEC HFD:        r={r_s5_ea_hfd:+.3f}{sig_label(p_s5_ea_hfd)}')

C_E1='#2166AC'; C_E2='#B2182B'
C_CEIL='#555555'; C_SEAS5='#E88C1F'; C_SEAS5H='#FFC87A'

# ── Figure ──────────────────────────────────────────────────────────────────
fig=plt.figure(figsize=(17/2.54,8/2.54))
gs=gridspec.GridSpec(1,3,figure=fig,
                     top=0.90,bottom=0.14,left=0.08,right=0.98,
                     wspace=0.38)

# ── Helper: skill bar panel ──────────────────────────────────────────────────
def skill_panel(ax, r_ceil_full, r_ceil_sp, r_s5_circ, r_s5_hfd,
                p_ceil_sp, p_s5_circ, p_s5_hfd,
                n_full, n_sp, color, title, label):
    metrics=[
        ('Statistical\nceiling\n(LOYO, 42 yr)', r_ceil_full, p_loyo_kj if color==C_E1 else p_loyo_sec, n_full, C_CEIL, None),
        ('Statistical\nceiling\n(LOYO, S5 period)', r_ceil_sp, p_ceil_sp, n_sp, C_CEIL, '///'),
        ('SEAS5\nZ200 skill\n(1993–2016)', r_s5_circ, p_s5_circ, n_sp, C_SEAS5, None),
        ('SEAS5\n→ HFD\n(downscaled)', r_s5_hfd, p_s5_hfd, n_sp, C_SEAS5H, '///'),
    ]
    xs=np.arange(len(metrics))
    for xi,(lbl,r,p,n,c,hatch) in enumerate(metrics):
        if np.isnan(r): continue
        bar=ax.bar(xi,abs(r),color=c,alpha=0.85,edgecolor='#333',lw=0.6,
                    width=0.6,zorder=3,hatch=hatch)
        s=sig_label(p)
        ypos=abs(r)+0.02
        ax.text(xi,ypos,s if s!='n.s.' else 'n.s.',ha='center',va='bottom',
                fontsize=6.5,color=c if s!='n.s.' else '#888',
                fontweight='bold' if s!='n.s.' else 'normal')
        ax.text(xi,abs(r)/2,f'{r:+.2f}',ha='center',va='center',
                fontsize=6.5,color='white',fontweight='bold')
    # significance threshold lines
    ax.axhline(sig95(n_full),color=C_CEIL,lw=0.8,ls=':',alpha=0.6,
                label=f'p<0.05 (n={n_full})')
    if n_sp>5:
        ax.axhline(sig95(n_sp),color=C_SEAS5,lw=0.8,ls=':',alpha=0.6,
                    label=f'p<0.05 (n={n_sp})')
    ax.set_xticks(xs); ax.set_xticklabels([m[0] for m in metrics],fontsize=6.0)
    ax.set_ylabel('Pearson |r|',fontsize=7.5)
    ax.set_ylim(0,0.85)
    ax.set_title(title,fontsize=7.8,pad=3,color=color,fontweight='bold')
    ax.text(0.03,0.97,label,transform=ax.transAxes,fontsize=8.5,fontweight='bold',va='top')
    ax.legend(fontsize=5.5,loc='upper right',handlelength=1.5,borderpad=0.3,
               framealpha=0.8)
    despine(ax)

ax_a=fig.add_subplot(gs[0,0])
skill_panel(ax_a,
            r_loyo_kj, r_loyo_kj_sp, r_s5_kj_circ, r_s5_kj_hfd,
            p_loyo_kj_sp, p_s5_kj_circ, p_s5_kj_hfd,
            n_full, int(ok_kj.sum()),
            C_E1, 'Korea–Japan HFD\n(Pathway 1)', '(a)')

ax_b=fig.add_subplot(gs[0,1])
skill_panel(ax_b,
            r_loyo_sec, r_loyo_sec_sp, r_s5_ea_circ, r_s5_ea_hfd,
            p_loyo_sec_sp, p_s5_ea_circ, p_s5_ea_hfd,
            n_full, int(ok_ea.sum()),
            C_E2, 'SE China HFD\n(Pathway 2)', '(b)')

# ── (c) LOYO time series — both pathways ─────────────────────────────────────
ax_c=fig.add_subplot(gs[0,2])
kj_obs_z=(hfd_kj_dt-hfd_kj_dt.mean())/hfd_kj_dt.std()
kj_pred_z=(pred_kj_full-np.nanmean(pred_kj_full))/np.nanstd(pred_kj_full)
sec_obs_z=(hfd_sec_dt-hfd_sec_dt.mean())/hfd_sec_dt.std()
sec_pred_z=(pred_sec_full-np.nanmean(pred_sec_full))/np.nanstd(pred_sec_full)

ax_c.plot(YEARS_FULL,kj_obs_z,color=C_E1,lw=1.0,alpha=0.9,label='KJ HFD obs.')
ax_c.plot(YEARS_FULL,kj_pred_z,color=C_E1,lw=0.9,ls='--',alpha=0.7,label='KJ LOYO pred.')
ax_c.plot(YEARS_FULL,sec_obs_z,color=C_E2,lw=1.0,alpha=0.9,label='SEC HFD obs.')
ax_c.plot(YEARS_FULL,sec_pred_z,color=C_E2,lw=0.9,ls='--',alpha=0.7,label='SEC LOYO pred.')
ax_c.axhline(0,color='k',lw=0.4,ls=':')
ax_c.text(0.97,0.97,f'KJ LOYO r = {r_loyo_kj:+.3f}{sig_label(p_loyo_kj)}\nSEC LOYO r = {r_loyo_sec:+.3f}{sig_label(p_loyo_sec)}',
           transform=ax_c.transAxes,fontsize=6.5,ha='right',va='top',color='#333')
ax_c.legend(fontsize=5.8,loc='lower left',ncol=2,handlelength=1.2,
             borderpad=0.3,columnspacing=0.5,framealpha=0.8)
ax_c.set_xlim(1980,2025); ax_c.set_ylabel('Std. anomaly',fontsize=7.5)
ax_c.set_title('LOYO prediction vs observed\n(statistical ceiling)',
                fontsize=7.5,pad=3,color='#333',fontweight='bold')
ax_c.text(0.03,0.97,'(c)',transform=ax_c.transAxes,fontsize=8.5,fontweight='bold',va='top')
despine(ax_c)

# Legend for bar colors
leg_patches=[
    mpatches.Patch(facecolor=C_CEIL,alpha=0.85,edgecolor='#333',lw=0.5,label='Statistical (LOYO)'),
    mpatches.Patch(facecolor=C_SEAS5,alpha=0.85,edgecolor='#333',lw=0.5,label='SEAS5 Z200 skill'),
    mpatches.Patch(facecolor=C_SEAS5H,alpha=0.85,edgecolor='#333',lw=0.5,label='SEAS5 → HFD downscaled'),
]
fig.legend(handles=leg_patches,loc='lower center',ncol=3,fontsize=6.2,
           frameon=False,bbox_to_anchor=(0.40,0.00))

fig.suptitle('Predictability ceiling vs. SEAS5 seasonal forecast for East Asian flash drought (JA)',
             fontsize=8.2,fontweight='bold',y=0.97)

out=f'{OUT_DIR}/Fig5_Predictability.png'
plt.savefig(out,dpi=450)
plt.savefig(out.replace('.png','.pdf'))
print(f'Saved: {out}')
plt.close()
