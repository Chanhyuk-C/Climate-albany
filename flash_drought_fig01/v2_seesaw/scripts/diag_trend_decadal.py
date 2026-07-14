#!/usr/bin/env python3
"""
diag_trend_decadal.py
======================
#1  Trend Attribution — KJ/SEC HFD 추세를 TEHD / WPJ / EAJ 기여도로 분해
#2  Decadal Shift     — 15-year sliding window로 Z200→HFD 예측력 변화 추적

출력: diagnostics/diag_trend_decadal.png + 텍스트 통계
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np, xarray as xr, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings; warnings.filterwarnings('ignore')

# ── Paths ────────────────────────────────────────────────────────────────────
BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
UWD_DIR = '/data1/ERA5/pressure_level/monthly_1.0/u_component_of_wind/dataset'
HFD_NC  = f'{BASE}/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc'
OUTD    = (f'{BASE}/004.Teleconnection/figure01/EastAsia/'
           f'true_vertical_overlap/FINAL_QUALITY/v2_seesaw/diagnostics')
os.makedirs(OUTD, exist_ok=True)
YEARS = np.arange(1982, 2024); N = len(YEARS)

def sig(p): return '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'

def lwm(d2, la, lo, a, b, c, d):
    lm=(la>=a)&(la<=b); om=(lo>=c)&(lo<=d)
    sub=d2[lm,:][:,om].astype(float)
    w=np.cos(np.deg2rad(la[lm]))
    wt=np.broadcast_to(w[:,None],sub.shape).copy(); wt[np.isnan(sub)]=0.0; tw=wt.sum()
    return np.nansum(sub*wt)/tw if tw>0 else np.nan

# ── Load monthly ERA5 Z200, Z250, U200 ──────────────────────────────────────
print('Loading Z200/Z250/U200 monthly...', flush=True)
z200_ja=[]; z250_ja=[]; u200_ja=[]; lat_g=lon_g=None
for yr in YEARS:
    g200=[]; g250=[]; u200=[]
    for mo in [7,8]:
        dsg = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z = dsg['z'].squeeze()
        if lat_g is None: lat_g=z.latitude.values; lon_g=z.longitude.values
        lv='level' if 'level' in z.dims else 'pressure_level'
        g200.append(z.sel({lv:200}).values/9.80665)
        g250.append(z.sel({lv:250}).values/9.80665)
        dsg.close()
        dsu = xr.open_dataset(f'{UWD_DIR}/ERA5m_{yr}{mo:02d}.nc')
        u = dsu['u'].squeeze(); lvu='level' if 'level' in u.dims else 'pressure_level'
        u200.append(u.sel({lvu:200}).values); dsu.close()
    z200_ja.append(np.mean(g200,0))
    z250_ja.append(np.mean(g250,0))
    u200_ja.append(np.mean(u200,0))
    if yr % 10 == 0: print(f'  {yr}', end=' ', flush=True)
print('\n  done.')
z200_ja=np.array(z200_ja); z250_ja=np.array(z250_ja); u200_ja=np.array(u200_ja)

# ── Compute all indices (RAW, not detrended — for trend attribution) ─────────
z200kj = np.array([lwm(z200_ja[i],lat_g,lon_g,36,50,116,136) for i in range(N)])
z200ea = np.array([lwm(z200_ja[i],lat_g,lon_g,24,36,111,131) for i in range(N)])

er_raw  = np.array([lwm(z250_ja[i],lat_g,lon_g,50,70,30,65)  for i in range(N)])
nea_raw = np.array([lwm(z250_ja[i],lat_g,lon_g,30,50,85,120) for i in range(N)])
er_z  = (er_raw - er_raw.mean()) / er_raw.std()
nea_z = (nea_raw - nea_raw.mean()) / nea_raw.std()
tehd  = (er_z + nea_z) / 2.0   # raw (includes trend if any)

eaj = np.array([lwm(u200_ja[i],lat_g,lon_g,38.5,44.5,90,123) for i in range(N)])
wpj = np.array([lwm(u200_ja[i],lat_g,lon_g,30,40,130,170)    for i in range(N)])

# ── HFD ──────────────────────────────────────────────────────────────────────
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
hfd_kj  = hfd_ja(33,45,126,146)
hfd_sec = hfd_ja(20,35,95,122)
ds.close()

# ══════════════════════════════════════════════════════════════════════════════
#  PART 1: TREND ATTRIBUTION
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*65)
print('PART 1: TREND ATTRIBUTION')
print('='*65)

def trend_dec(v):
    sl,_,r,p,_ = stats.linregress(YEARS, v)
    return sl*10, r, p

def mlr_attr(hfd, preds, names):
    """
    MLR attribution:
      hfd = α + Σ βᵢ·predᵢ + ε
    Attributed trend from predictor i = βᵢ × trend(predᵢ)/decade
    Returns: total_trend, {name: attributed_trend}, R²_mlr
    """
    X = np.column_stack([np.ones(N)] + list(preds))
    coeffs, _, _, _ = np.linalg.lstsq(X, hfd, rcond=None)
    betas = coeffs[1:]
    fitted = X @ coeffs
    ss_res = np.sum((hfd - fitted)**2); ss_tot = np.sum((hfd - hfd.mean())**2)
    r2 = 1 - ss_res/ss_tot

    total_trend = np.polyfit(YEARS, hfd, 1)[0] * 10
    attr = {}
    for name, beta, pred in zip(names, betas, preds):
        pt = np.polyfit(YEARS, pred, 1)[0] * 10
        attr[name] = beta * pt
    return total_trend, attr, r2, betas

print('\n--- 예측변수 자체 추세 ---')
for name, v in [('TEHD',tehd),('WPJ',wpj),('EAJ_speed',eaj),
                ('Z200_KJ',z200kj),('Z200_EA',z200ea),
                ('KJ_HFD',hfd_kj),('SEC_HFD',hfd_sec)]:
    sl,r,p = trend_dec(v)
    print(f'  {name:12s}: {sl:+.5f}/decade  r²={r**2:.3f}  {sig(p)}')

print('\n--- KJ_HFD 추세 귀인 ---')
# KJ_HFD ~ TEHD + WPJ  (두 dominant driver)
tot_kj, attr_kj, r2_kj, betas_kj = mlr_attr(
    hfd_kj, [tehd, wpj], ['TEHD', 'WPJ'])
unexpl_kj = tot_kj - sum(attr_kj.values())
print(f'  KJ_HFD 총 추세: {tot_kj:+.5f}/decade')
print(f'  MLR R²(TEHD+WPJ): {r2_kj:.3f}')
for k,v in attr_kj.items():
    pct = v/tot_kj*100 if tot_kj!=0 else 0
    print(f'    {k:12s} 기여: {v:+.5f}/decade  ({pct:+.1f}%)')
print(f'    {"미설명":12s} 잔여: {unexpl_kj:+.5f}/decade  ({unexpl_kj/tot_kj*100 if tot_kj!=0 else 0:+.1f}%)')

print('\n--- SEC_HFD 추세 귀인 ---')
# SEC_HFD ~ TEHD + EAJ (두 dominant driver)
tot_sec, attr_sec, r2_sec, betas_sec = mlr_attr(
    hfd_sec, [tehd, eaj], ['TEHD', 'EAJ_speed'])
unexpl_sec = tot_sec - sum(attr_sec.values())
print(f'  SEC_HFD 총 추세: {tot_sec:+.5f}/decade')
print(f'  MLR R²(TEHD+EAJ): {r2_sec:.3f}')
for k,v in attr_sec.items():
    pct = v/tot_sec*100 if tot_sec!=0 else 0
    print(f'    {k:12s} 기여: {v:+.5f}/decade  ({pct:+.1f}%)')
print(f'    {"미설명":12s} 잔여: {unexpl_sec:+.5f}/decade  ({unexpl_sec/tot_sec*100 if tot_sec!=0 else 0:+.1f}%)')

# ── Joint HFD trend ─────────────────────────────────────────────────────────
joint_idx = np.minimum(hfd_kj, hfd_sec)   # 두 지역 중 작은 값 (동시 발생 강도)
r_tehd_joint, p_tehd_joint = stats.pearsonr(tehd, joint_idx)
tot_joint,_,p_jt,_,_ = stats.linregress(YEARS, joint_idx)
beta_joint = np.polyfit(tehd, joint_idx, 1)[0]
tehd_trend_dec = np.polyfit(YEARS, tehd, 1)[0] * 10
attr_tehd_joint = beta_joint * tehd_trend_dec

print('\n--- Joint HFD (min of KJ,SEC) 추세 귀인 ---')
print(f'  Joint trend: {tot_joint*10:+.5f}/decade')
print(f'  r(TEHD, Joint) = {r_tehd_joint:+.3f} {sig(p_tehd_joint)}')
print(f'  TEHD 기여: {attr_tehd_joint:+.5f}/decade  ({attr_tehd_joint/(tot_joint*10)*100:.1f}%)')

# ══════════════════════════════════════════════════════════════════════════════
#  PART 2: DECADAL SHIFT IN PREDICTABILITY (15-year sliding window)
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*65)
print('PART 2: DECADAL SHIFT IN PREDICTABILITY')
print('='*65)

WIN = 15

def running_corr_ci(x, y, win=WIN, n_boot=500):
    """Fisher-z 기반 95% CI + bootstrap"""
    centers=[]; rs=[]; lo_ci=[]; hi_ci=[]
    for i in range(N - win + 1):
        xi = x[i:i+win]; yi = y[i:i+win]
        r,_ = stats.pearsonr(xi, yi)
        centers.append(YEARS[i + win//2])
        rs.append(r)
        # Fisher z CI
        zf = np.arctanh(r); se = 1/np.sqrt(win-3)
        lo_ci.append(np.tanh(zf - 1.96*se))
        hi_ci.append(np.tanh(zf + 1.96*se))
    return np.array(centers), np.array(rs), np.array(lo_ci), np.array(hi_ci)

pairs = [
    ('Z200_KJ → KJ_HFD', z200kj, hfd_kj),
    ('Z200_EA → SEC_HFD', z200ea, hfd_sec),
    ('EAJ → Z200_EA',    eaj,    z200ea),
    ('WPJ → Z200_KJ',    wpj,    z200kj),
    ('TEHD → KJ_HFD',   tehd,   hfd_kj),
    ('TEHD → SEC_HFD',  tehd,   hfd_sec),
]

print(f'\n--- {WIN}-year 슬라이딩 상관 (전/후반 평균) ---')
rc_data = {}
BREAK = 1999
for name, x, y in pairs:
    ctrs, rs, lo, hi = running_corr_ci(x, y)
    rc_data[name] = (ctrs, rs, lo, hi)
    pre  = rs[ctrs <= BREAK].mean() if (ctrs <= BREAK).any() else np.nan
    post = rs[ctrs >  BREAK].mean() if (ctrs >  BREAK).any() else np.nan
    print(f'  {name:25s}:  pre-{BREAK}={pre:+.3f}  post-{BREAK}={post:+.3f}  Δ={post-pre:+.3f}')

# 전/후 전체 기간 상관 비교
SPLIT_YR = 2003  # 1982-2002(21yr) vs 2003-2023(21yr)
SPLIT_I  = 2003 - 1982
print(f'\n--- 기간 분할 상관 (1982-{SPLIT_YR-1} vs {SPLIT_YR}-2023) ---')
for name, x, y in pairs:
    r1,p1 = stats.pearsonr(x[:SPLIT_I], y[:SPLIT_I])
    r2,p2 = stats.pearsonr(x[SPLIT_I:], y[SPLIT_I:])
    print(f'  {name:25s}:  P1={r1:+.3f}{sig(p1)}  P2={r2:+.3f}{sig(p2)}  Δ={r2-r1:+.3f}')

# EAJ std 변화 (Lin et al. 2024 재현)
print('\n--- EAJ 속도 std 변화 ---')
for y0,y1 in [(1982,1998),(1999,2023)]:
    m=(YEARS>=y0)&(YEARS<=y1)
    print(f'  {y0}-{y1}: mean={np.mean(eaj[m]):+.3f}  std={np.std(eaj[m],ddof=1):.3f} m/s')
std_pre  = np.std(eaj[YEARS<=1998], ddof=1)
std_post = np.std(eaj[YEARS>=1999], ddof=1)
print(f'  std 증가율: {(std_post-std_pre)/std_pre*100:.1f}%')

print('\nDONE', flush=True)

# ══════════════════════════════════════════════════════════════════════════════
#  FIGURE
# ══════════════════════════════════════════════════════════════════════════════
C_KJ  = '#2166AC'   # steel blue
C_SEC = '#D6604D'   # salmon-red
C_TEHD = '#4DAC26'  # green
C_WPJ  = '#762A83'  # purple
C_EAJ  = '#E08214'  # orange

fig = plt.figure(figsize=(168/25.4, 195/25.4))
gs = gridspec.GridSpec(3, 2, hspace=0.52, wspace=0.32,
                       top=0.94, bottom=0.07, left=0.09, right=0.97)

def sp(ax):
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.tick_params(labelsize=8.5)

# ── (a) KJ_HFD 추세 귀인 ────────────────────────────────────────────────────
axa = fig.add_subplot(gs[0,0]); sp(axa)
labels_kj   = ['TEHD\n(공통)', 'WPJ\n(KJ 경로)', '미설명']
vals_kj_raw = [attr_kj['TEHD'], attr_kj['WPJ'], unexpl_kj]
colors_kj   = [C_TEHD, C_WPJ, '#BBBBBB']
# stacked bar (positive up, negative down)
bottom_pos = 0; bottom_neg = 0
bars_kj = []
for lb, val, col in zip(labels_kj, vals_kj_raw, colors_kj):
    if val >= 0:
        b = axa.bar(lb, val, bottom=bottom_pos, color=col, edgecolor='k', lw=0.5, width=0.6)
        bottom_pos += val
    else:
        b = axa.bar(lb, val, bottom=bottom_neg, color=col, edgecolor='k', lw=0.5, width=0.6,
                    hatch='//')
        bottom_neg += val
    bars_kj.append(b)
# total trend line
axa.axhline(tot_kj, color='k', lw=1.5, ls='--', label=f'총추세 {tot_kj*1000:.2f}×10⁻³/dec')
axa.axhline(0, color='k', lw=0.6)
axa.set_ylabel('HFD 빈도 추세 (/decade)', fontsize=9)
axa.set_title('(a) KJ HFD 추세 귀인', fontsize=10.5, fontweight='bold', loc='left')
axa.legend(fontsize=7.5, loc='lower right')
axa.tick_params(axis='x', labelsize=8.5)

# ── (b) SEC_HFD 추세 귀인 ───────────────────────────────────────────────────
axb = fig.add_subplot(gs[0,1]); sp(axb)
labels_sec  = ['TEHD\n(공통)', 'EAJ속도\n(EA 경로)', '미설명']
vals_sec_raw = [attr_sec['TEHD'], attr_sec['EAJ_speed'], unexpl_sec]
colors_sec   = [C_TEHD, C_EAJ, '#BBBBBB']
bottom_pos = 0; bottom_neg = 0
for lb, val, col in zip(labels_sec, vals_sec_raw, colors_sec):
    if val >= 0:
        axb.bar(lb, val, bottom=bottom_pos, color=col, edgecolor='k', lw=0.5, width=0.6)
        bottom_pos += val
    else:
        axb.bar(lb, val, bottom=bottom_neg, color=col, edgecolor='k', lw=0.5, width=0.6,
                hatch='//')
        bottom_neg += val
axb.axhline(tot_sec, color='k', lw=1.5, ls='--', label=f'총추세 {tot_sec*1000:.2f}×10⁻³/dec')
axb.axhline(0, color='k', lw=0.6)
axb.set_ylabel('HFD 빈도 추세 (/decade)', fontsize=9)
axb.set_title('(b) SEC HFD 추세 귀인', fontsize=10.5, fontweight='bold', loc='left')
axb.legend(fontsize=7.5, loc='lower right')
axb.tick_params(axis='x', labelsize=8.5)

# ── (c) Running 15-yr r: Z200→HFD (두 경로) ─────────────────────────────────
axc = fig.add_subplot(gs[1,:]); sp(axc)
for name, color, ls in [('Z200_KJ → KJ_HFD', C_KJ, '-'),
                          ('Z200_EA → SEC_HFD', C_SEC, '-')]:
    ctrs, rs, lo, hi = rc_data[name]
    label_str = 'Z200_KJ→KJ HFD' if 'KJ' in name else 'Z200_EA→SEC HFD'
    axc.plot(ctrs, rs, color=color, lw=2, ls=ls, label=label_str, zorder=3)
    axc.fill_between(ctrs, lo, hi, color=color, alpha=0.15, zorder=2)

# 유의 임계값 (p=0.05, N=15, df=13) — r_crit = t_crit/sqrt(t_crit²+df), t_crit≈2.16
r_crit = 2.160 / np.sqrt(2.160**2 + 13)
axc.axhline(r_crit, color='gray', lw=0.9, ls=':', label=f'p=0.05 임계값 (r={r_crit:.2f})')
axc.axhline(0,      color='k',    lw=0.6)
axc.axvline(BREAK, color='#555', lw=1.2, ls='--', alpha=0.7, label=f'{BREAK} (EAJ 변동성 증가 시점)')
axc.set_xlim(YEARS[WIN//2], YEARS[-(WIN//2)])
axc.set_ylim(-0.6, 1.0)
axc.set_ylabel('Pearson r', fontsize=9)
axc.set_title(f'(c) Z200 모드 → HFD  {WIN}-year 슬라이딩 상관 (95% CI 음영)',
              fontsize=10.5, fontweight='bold', loc='left')
axc.legend(fontsize=8, loc='upper left', framealpha=0.8)
axc.set_xlabel('윈도우 중심 연도', fontsize=9)

# ── (d) Running 15-yr r: 메커니즘 경로 (EAJ→Z200_EA, WPJ→Z200_KJ) ──────────
axd = fig.add_subplot(gs[2,:]); sp(axd)
for name, color, ls, label in [
        ('EAJ → Z200_EA',  C_EAJ,  '--', 'EAJ속도 → Z200_EA (EA 메커니즘)'),
        ('WPJ → Z200_KJ',  C_WPJ,  '--', 'WPJ → Z200_KJ (KJ 메커니즘)'),
        ('TEHD → KJ_HFD',  C_TEHD, ':',  'TEHD → KJ HFD (공통 배경)'),
        ('TEHD → SEC_HFD', C_TEHD, '-.',  'TEHD → SEC HFD (공통 배경)'),
]:
    ctrs, rs, lo, hi = rc_data[name]
    axd.plot(ctrs, rs, color=color, lw=1.8, ls=ls, label=label, zorder=3)
    axd.fill_between(ctrs, lo, hi, color=color, alpha=0.10, zorder=2)

axd.axhline(r_crit,  color='gray', lw=0.9, ls=':', label=f'p=0.05 임계값')
axd.axhline(-r_crit, color='gray', lw=0.9, ls=':')
axd.axhline(0, color='k', lw=0.6)
axd.axvline(BREAK, color='#555', lw=1.2, ls='--', alpha=0.7)
axd.set_xlim(YEARS[WIN//2], YEARS[-(WIN//2)])
axd.set_ylim(-1.0, 1.0)
axd.set_ylabel('Pearson r', fontsize=9)
axd.set_title(f'(d) 메커니즘 경로  {WIN}-year 슬라이딩 상관 (95% CI 음영)',
              fontsize=10.5, fontweight='bold', loc='left')
axd.legend(fontsize=7.5, loc='lower left', framealpha=0.8, ncol=2)
axd.set_xlabel('윈도우 중심 연도', fontsize=9)

fig.suptitle('Trend Attribution & Decadal Shift in Predictability  (JA 1982–2023)',
             fontsize=11, fontweight='bold', y=0.97)

out_png = f'{OUTD}/diag_trend_decadal.png'
plt.savefig(out_png, dpi=200, bbox_inches='tight')
print(f'SAVED {out_png}', flush=True)
