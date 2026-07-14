import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np, xarray as xr
from scipy import stats
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings; warnings.filterwarnings('ignore')

BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
UWD_DIR = '/data1/ERA5/pressure_level/monthly_1.0/u_component_of_wind/dataset'
HFD_NC  = f'{BASE}/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc'
OUT     = f'{BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/v2_seesaw'
YEARS   = np.arange(1982, 2024)

def detrend(yr, v): return v - np.polyval(np.polyfit(yr, v, 1), yr)
def lwm(d2, la, lo, a, b, c, d):
    lm=(la>=a)&(la<=b); om=(lo>=c)&(lo<=d)
    sub=d2[lm,:][:,om].astype(float)
    w=np.cos(np.deg2rad(la[lm]))
    wt=np.broadcast_to(w[:,None],sub.shape).copy(); wt[np.isnan(sub)]=0.0; tw=wt.sum()
    return np.nansum(sub*wt)/tw if tw>0 else np.nan
def sig(p): return '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'
def pcorr(x, y, z):
    rx=np.polyfit(z,x,1); ry=np.polyfit(z,y,1)
    return stats.pearsonr(x-np.polyval(rx,z), y-np.polyval(ry,z))

# ── Load Z200, U200 ───────────────────────────────────────────────────────────
print('Loading Z200 + U200...')
gph200_JA=[]; gph250_JA=[]; u200_JA=[]; lat_g=lon_g=None
for yr in YEARS:
    g200, g250, uu = [], [], []
    for mo in [7,8]:
        dsg = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z = dsg['z'].squeeze()
        if lat_g is None: lat_g=z.latitude.values; lon_g=z.longitude.values
        lv='level' if 'level' in z.dims else 'pressure_level'
        g200.append(z.sel({lv:200}).values/9.80665)
        g250.append(z.sel({lv:250}).values/9.80665); dsg.close()
        dsu = xr.open_dataset(f'{UWD_DIR}/ERA5m_{yr}{mo:02d}.nc')
        u = dsu['u'].squeeze(); lvu='level' if 'level' in u.dims else 'pressure_level'
        uu.append(u.sel({lvu:200}).values); dsu.close()
    gph200_JA.append(np.mean(g200,0)); gph250_JA.append(np.mean(g250,0))
    u200_JA.append(np.mean(uu,0))
gph200_JA=np.array(gph200_JA); gph250_JA=np.array(gph250_JA); u200_JA=np.array(u200_JA)

# ── Indices ───────────────────────────────────────────────────────────────────
z200kj = np.array([lwm(gph200_JA[i],lat_g,lon_g,36,50,116,136) for i in range(len(YEARS))])
z200ea = np.array([lwm(gph200_JA[i],lat_g,lon_g,24,36,111,131) for i in range(len(YEARS))])

# WPJ: U200, 30-40N, 130-170E
lat_wpj=(lat_g>=30)&(lat_g<=40); lon_wpj=(lon_g>=130)&(lon_g<=170)
w_wpj=np.cos(np.deg2rad(lat_g[lat_wpj]))
wpj = np.array([np.average(u200_JA[i][lat_wpj,:][:,lon_wpj].mean(1),weights=w_wpj)
                for i in range(len(YEARS))])

# TEHD (Jeong et al. 2025): GPH250 z-score of ER + NEA
er_raw  = np.array([lwm(gph250_JA[i],lat_g,lon_g,50,70,30,65)  for i in range(len(YEARS))])
nea_raw = np.array([lwm(gph250_JA[i],lat_g,lon_g,30,50,85,120) for i in range(len(YEARS))])
er_z  = (er_raw  - er_raw.mean())  / er_raw.std()
nea_z = (nea_raw - nea_raw.mean()) / nea_raw.std()
tehd  = (er_z + nea_z) / 2.0

# HFD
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
hfd_kj  = (hfd_ja(30,45,130,145)+hfd_ja(33,43,125,132))/2
hfd_sec = hfd_ja(20,35,95,122)
ds.close()

dt = lambda v: detrend(YEARS, v)
tehd_dt=dt(tehd); kj_dt=dt(z200kj); ea_dt=dt(z200ea)
wpj_dt=dt(wpj); kj_hfd=dt(hfd_kj); sec_hfd=dt(hfd_sec)

# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*65)
print('1. TEHD paradox 분해')
print('='*65)

# Step 1: TEHD의 Z200_KJ 설명력
r_tk, p_tk = stats.pearsonr(tehd_dt, kj_dt)
print(f'\n  r(TEHD, Z200_KJ) = {r_tk:+.3f} {sig(p_tk)}  [설명분산 {r_tk**2*100:.1f}%]')

# Step 2: Z200_KJ의 TEHD 잔차 → KJ_HFD
sl,ic=np.polyfit(tehd_dt, kj_dt, 1)
kj_resid = kj_dt - (sl*tehd_dt + ic)   # TEHD 제거 후 Z200_KJ 잔차
r_resid, p_resid = stats.pearsonr(kj_resid, kj_hfd)
print(f'  r(Z200_KJ 잔차[TEHD 제거], KJ_HFD) = {r_resid:+.3f} {sig(p_resid)}')
print(f'  → TEHD가 설명 못 하는 Z200_KJ 성분이 KJ HFD를 예측')

# Step 3: WPJ가 그 잔차를 설명하는가?
r_wpj_resid, p_wpj_resid = stats.pearsonr(wpj_dt, kj_resid)
r_wpj_kj, p_wpj_kj = stats.pearsonr(wpj_dt, kj_dt)
print(f'\n  r(WPJ, Z200_KJ)         = {r_wpj_kj:+.3f} {sig(p_wpj_kj)}')
print(f'  r(WPJ, Z200_KJ잔차)     = {r_wpj_resid:+.3f} {sig(p_wpj_resid)}')
r_tehd_wpj, p_tehd_wpj = stats.pearsonr(tehd_dt, wpj_dt)
print(f'  r(TEHD, WPJ)             = {r_tehd_wpj:+.3f} {sig(p_tehd_wpj)}')
print(f'  → TEHD는 WPJ를 약화시키는가?')

print('\n' + '='*65)
print('2. 복합 조건 분석 (TEHD × WPJ 조합별 KJ HFD)')
print('='*65)

# 4개 사분면: TEHD 상/하 × WPJ 상/하 (각각 중앙값 기준)
tehd_hi = tehd_dt > 0; tehd_lo = tehd_dt <= 0
wpj_hi  = wpj_dt  > 0; wpj_lo  = wpj_dt  <= 0

quads = {
    'TEHD↑ + WPJ↑': tehd_hi & wpj_hi,   # ridge but jet still strong
    'TEHD↑ + WPJ↓': tehd_hi & wpj_lo,   # ridge + jet retracted → KJ HFD?
    'TEHD↓ + WPJ↑': tehd_lo & wpj_hi,
    'TEHD↓ + WPJ↓': tehd_lo & wpj_lo,
}
print(f'\n  {"조건":22s}  n   KJ_HFD(dt)  SEC_HFD(dt)  Z200_KJ(dt)')
for name, mask in quads.items():
    n = mask.sum()
    kj_m  = np.nanmean(kj_hfd[mask])
    sec_m = np.nanmean(sec_hfd[mask])
    kj_z  = np.nanmean(kj_dt[mask])
    print(f'  {name:22s}  {n:2d}  {kj_m:+.4f}      {sec_m:+.4f}      {kj_z:+.1f}m')

print('\n  → "TEHD↑+WPJ↓" 조건이 가장 높은 KJ HFD를 보이는지 확인')

print('\n' + '='*65)
print('3. 다중회귀: TEHD + WPJ → KJ_HFD')
print('='*65)

# OLS: KJ_HFD = a*TEHD + b*WPJ + c*Z200_KJ + ...
from numpy.linalg import lstsq

def mlr(y, *xs, names=None):
    X = np.column_stack([np.ones(len(y))] + list(xs))
    coef,_,_,_ = lstsq(X, y, rcond=None)
    pred = X @ coef
    r,p = stats.pearsonr(pred, y)
    if names is None: names=[f'X{i}' for i in range(len(xs))]
    print(f'  R={r:+.3f}{sig(p)}  intercept={coef[0]:+.4f}', end='')
    for n_,c_ in zip(names,coef[1:]): print(f'  {n_}={c_:+.4f}', end='')
    print()
    return pred, r, p

print('\n  단순 회귀:')
for name, x in [('TEHD alone', tehd_dt), ('WPJ alone', wpj_dt),
                  ('Z200_KJ alone', kj_dt)]:
    r,p = stats.pearsonr(x, kj_hfd)
    print(f'  r({name:15s}, KJ_HFD) = {r:+.3f} {sig(p)}')

print('\n  다중 회귀:')
print('  TEHD + WPJ:', end=' '); mlr(kj_hfd, tehd_dt, wpj_dt,
                                      names=['TEHD','WPJ'])
print('  TEHD + Z200_KJ:', end=' '); mlr(kj_hfd, tehd_dt, kj_dt,
                                          names=['TEHD','Z200_KJ'])
print('  WPJ + Z200_KJ:', end=' '); mlr(kj_hfd, wpj_dt, kj_dt,
                                         names=['WPJ','Z200_KJ'])
print('  TEHD + WPJ + Z200_KJ:', end=' '); mlr(kj_hfd, tehd_dt, wpj_dt, kj_dt,
                                                 names=['TEHD','WPJ','Z200_KJ'])

print('\n' + '='*65)
print('4. 메커니즘: TEHD가 Z200_KJ를 키우지만 WPJ도 같이 강화?')
print('='*65)
# TEHD 강한 해에 WPJ 분포
tehd_top = np.argsort(tehd_dt)[-10:]   # TEHD 상위 10년
tehd_bot = np.argsort(tehd_dt)[:10]    # TEHD 하위 10년
print(f'\n  TEHD 상위 10년 WPJ 평균: {wpj_dt[tehd_top].mean():+.3f} m/s')
print(f'  TEHD 하위 10년 WPJ 평균: {wpj_dt[tehd_bot].mean():+.3f} m/s')
print(f'  → TEHD 강하면 WPJ도 강한지(양) 약한지(음) 확인')

print(f'\n  TEHD 상위 10년 KJ_HFD 평균: {kj_hfd[tehd_top].mean():+.4f}')
print(f'  TEHD 상위 10년이지만 WPJ도 강한 해:')
both_hi = tehd_top[wpj_dt[tehd_top] > 0]
both_lo = tehd_top[wpj_dt[tehd_top] <= 0]
print(f'    TEHD↑+WPJ↑ ({len(both_hi)}년): KJ_HFD={kj_hfd[both_hi].mean():+.4f}  '
      f'Years={YEARS[both_hi].tolist()}')
print(f'    TEHD↑+WPJ↓ ({len(both_lo)}년): KJ_HFD={kj_hfd[both_lo].mean():+.4f}  '
      f'Years={YEARS[both_lo].tolist()}')

print('\n' + '='*65)
print('5. 편상관으로 TEHD vs WPJ의 독립 기여 분리')
print('='*65)
r1,p1 = pcorr(tehd_dt, kj_hfd, wpj_dt)
r2,p2 = pcorr(wpj_dt,  kj_hfd, tehd_dt)
r3,p3 = pcorr(kj_dt,   kj_hfd, tehd_dt)
r4,p4 = pcorr(kj_dt,   kj_hfd, wpj_dt)
print(f'  pcorr(TEHD,   KJ_HFD | WPJ)     = {r1:+.3f} {sig(p1)}')
print(f'  pcorr(WPJ,    KJ_HFD | TEHD)    = {r2:+.3f} {sig(p2)}')
print(f'  pcorr(Z200_KJ,KJ_HFD | TEHD)   = {r3:+.3f} {sig(p3)}')
print(f'  pcorr(Z200_KJ,KJ_HFD | WPJ)    = {r4:+.3f} {sig(p4)}')

# ── Figure ────────────────────────────────────────────────────────────────────
print('\nPlotting...')
C_KJ='#1565C0'; C_EA='#C62828'; C_T='#2E7D32'; C_W='#E65100'

fig = plt.figure(figsize=(18,12))
gs = gridspec.GridSpec(3,3, figure=fig, hspace=0.48, wspace=0.35,
                       top=0.93, bottom=0.06, left=0.07, right=0.97)

# (a) 4분면 scatter: TEHD vs WPJ, colored by KJ_HFD
ax0 = fig.add_subplot(gs[0,:2])
sc = ax0.scatter(tehd_dt, wpj_dt, c=kj_hfd, cmap='RdBu_r',
                  s=60, vmin=-np.abs(kj_hfd).max(), vmax=np.abs(kj_hfd).max(),
                  zorder=3, edgecolors='k', lw=0.4)
plt.colorbar(sc, ax=ax0, label='KJ HFD (detrended)', pad=0.01).ax.tick_params(labelsize=6)
ax0.axhline(0, color='k', lw=0.7, ls='--'); ax0.axvline(0, color='k', lw=0.7, ls='--')
for i, yr in enumerate(YEARS):
    if abs(kj_hfd[i]) > np.std(kj_hfd)*1.3:
        ax0.annotate(str(yr), (tehd_dt[i], wpj_dt[i]), fontsize=6.5,
                     xytext=(3,3), textcoords='offset points')
ax0.set_xlabel('TEHD (detrended)', fontsize=9)
ax0.set_ylabel('WPJ U200 (detrended, m/s)', fontsize=9)
ax0.set_title('(a) TEHD × WPJ 조합별 KJ HFD\n'
              '우하단(TEHD↑+WPJ↓) = KJ HFD 극대 예상', fontsize=9, fontweight='bold')
# quadrant labels
ax0.text( 0.7, 0.93, 'TEHD↑+WPJ↑', transform=ax0.transAxes,
         fontsize=8, color='gray', ha='center')
ax0.text( 0.7, 0.07, 'TEHD↑+WPJ↓\n(KJ HFD ↑↑?)', transform=ax0.transAxes,
         fontsize=8.5, color=C_KJ, fontweight='bold', ha='center')
ax0.text( 0.15, 0.07, 'TEHD↓+WPJ↓', transform=ax0.transAxes,
         fontsize=8, color='gray', ha='center')
ax0.tick_params(labelsize=7)

# (b) TEHD 잔차 vs KJ_HFD
ax1 = fig.add_subplot(gs[0,2])
sc1 = ax1.scatter(kj_resid, kj_hfd, c=YEARS, cmap='RdYlBu_r', s=35, alpha=0.85, zorder=3)
sl1,ic1,r1b,p1b,_ = stats.linregress(kj_resid, kj_hfd)
xr_ = np.array([kj_resid.min(), kj_resid.max()])
ax1.plot(xr_, sl1*xr_+ic1, color=C_KJ, lw=1.5)
plt.colorbar(sc1, ax=ax1, label='Year', pad=0.02).ax.tick_params(labelsize=6)
ax1.set_xlabel('Z200_KJ residual\n(TEHD 제거 후)', fontsize=8)
ax1.set_ylabel('KJ HFD (detrended)', fontsize=8)
ax1.set_title(f'(b) TEHD 제거 후 Z200_KJ → KJ_HFD\nr={r1b:+.3f}{sig(p1b)}',
              fontsize=8.5, fontweight='bold')
ax1.axhline(0,color='k',lw=0.4,ls=':'); ax1.axvline(0,color='k',lw=0.4,ls=':')
ax1.tick_params(labelsize=7)

# (c) 4분면 bar: 조건별 KJ HFD 평균
ax2 = fig.add_subplot(gs[1,0])
quad_names=['TEHD↑\nWPJ↑','TEHD↑\nWPJ↓','TEHD↓\nWPJ↑','TEHD↓\nWPJ↓']
quad_masks=[tehd_hi&wpj_hi, tehd_hi&wpj_lo, tehd_lo&wpj_hi, tehd_lo&wpj_lo]
quad_kj=[np.nanmean(kj_hfd[m]) for m in quad_masks]
quad_ns=[m.sum() for m in quad_masks]
colors_q=[C_T if v>0 else C_EA for v in quad_kj]
bars=ax2.bar(range(4), quad_kj, color=colors_q, alpha=0.78, edgecolor='k', lw=0.6)
for xi,(v,n) in enumerate(zip(quad_kj,quad_ns)):
    ax2.text(xi, v+(0.0005 if v>=0 else -0.001), f'n={n}', ha='center', fontsize=7.5)
ax2.axhline(0,color='k',lw=0.5)
ax2.set_xticks(range(4)); ax2.set_xticklabels(quad_names, fontsize=8)
ax2.set_ylabel('KJ HFD mean (detrended)', fontsize=8)
ax2.set_title('(c) 조건별 KJ HFD 평균\n(TEHD↑+WPJ↓가 핵심 복합조건)', fontsize=8.5, fontweight='bold')
ax2.tick_params(labelsize=7)

# (d) 같은 분석 SEC HFD로 비교
ax3 = fig.add_subplot(gs[1,1])
quad_sec=[np.nanmean(sec_hfd[m]) for m in quad_masks]
colors_s=[C_EA if v>0 else C_T for v in quad_sec]
ax3.bar(range(4), quad_sec, color=colors_s, alpha=0.78, edgecolor='k', lw=0.6)
for xi,(v,n) in enumerate(zip(quad_sec,quad_ns)):
    ax3.text(xi, v+(0.001 if v>=0 else -0.002), f'n={n}', ha='center', fontsize=7.5)
ax3.axhline(0,color='k',lw=0.5)
ax3.set_xticks(range(4)); ax3.set_xticklabels(quad_names, fontsize=8)
ax3.set_ylabel('SEC HFD mean (detrended)', fontsize=8)
ax3.set_title('(d) 조건별 SEC HFD 평균\n(비교: SEC는 TEHD↑+WPJ↑일 때 높은가?)', fontsize=8.5, fontweight='bold')
ax3.tick_params(labelsize=7)

# (e) 편상관 bar chart
ax4 = fig.add_subplot(gs[1,2])
pcorr_labels=['TEHD→KJ\n(|WPJ)', 'WPJ→KJ\n(|TEHD)', 'Z200_KJ→KJ\n(|TEHD)', 'Z200_KJ→KJ\n(|WPJ)']
pcorr_vals=[r1,r2,r3,r4]
pcorr_ps=[p1,p2,p3,p4]
cols_pc=[C_T,C_W,C_KJ,C_KJ]
ax4.bar(range(4), pcorr_vals, color=cols_pc, alpha=0.78, edgecolor='k', lw=0.5)
for xi,(v,pv) in enumerate(zip(pcorr_vals,pcorr_ps)):
    s=sig(pv)
    if s!='n.s.': ax4.text(xi, v+(0.02 if v>=0 else -0.04), s, ha='center',
                             fontsize=8, fontweight='bold')
ax4.axhline(0,color='k',lw=0.5)
ax4.set_xticks(range(4)); ax4.set_xticklabels(pcorr_labels, fontsize=7.5)
ax4.set_ylabel('Partial correlation', fontsize=8)
ax4.set_title('(e) 편상관: TEHD vs WPJ vs Z200_KJ\n→ KJ HFD에 대한 독립 기여', fontsize=8.5, fontweight='bold')
ax4.set_ylim(-0.5, 0.8); ax4.tick_params(labelsize=7)

# (f) 시계열: TEHD, WPJ, KJ_HFD
ax5 = fig.add_subplot(gs[2,:])
ax5b = ax5.twinx()
ax5.fill_between(YEARS, kj_hfd*500, alpha=0.18, color=C_KJ, label='KJ HFD ×500')
ax5.plot(YEARS, kj_hfd*500, color=C_KJ, lw=1.0, alpha=0.7)
ax5.plot(YEARS, tehd_dt, color=C_T, lw=1.5, label='TEHD (detrended)')
ax5b.plot(YEARS, wpj_dt, color=C_W, lw=1.2, ls='--', alpha=0.85, label='WPJ (detrended, m/s)')
ax5.axhline(0,color='k',lw=0.3,ls=':')
# Highlight TEHD↑+WPJ↓ years
for i in range(len(YEARS)):
    if tehd_dt[i]>0 and wpj_dt[i]<0:
        ax5.axvspan(YEARS[i]-0.4, YEARS[i]+0.4, alpha=0.15, color=C_KJ, zorder=0)
ax5.set_xlim(1981,2024); ax5.set_ylabel('TEHD / KJ_HFD×500', fontsize=8)
ax5b.set_ylabel('WPJ U200 (m/s)', fontsize=8, color=C_W)
lines1,lab1=ax5.get_legend_handles_labels(); lines2,lab2=ax5b.get_legend_handles_labels()
ax5.legend(lines1+lines2, lab1+lab2, fontsize=7.5, loc='upper left', ncol=3, framealpha=0.85)
ax5.set_title('(f) TEHD, WPJ, KJ HFD 시계열  |  파란 음영 = TEHD↑+WPJ↓ 복합조건 해',
              fontsize=9, fontweight='bold')
ax5.tick_params(labelsize=7); ax5b.tick_params(labelsize=7)

fig.suptitle('TEHD paradox: 왜 TEHD↑가 KJ HFD를 예측하지 못하는가?\n'
             '→ TEHD는 Z200_KJ를 키우지만(r=+0.578***), WPJ 약화를 보장하지 않기 때문',
             fontsize=10, fontweight='bold')

out_png = f'{OUT}/diag_TEHD_paradox.png'
plt.savefig(out_png, dpi=200, bbox_inches='tight')
print(f'\nSaved: {out_png}')
plt.close()
print('DONE')
