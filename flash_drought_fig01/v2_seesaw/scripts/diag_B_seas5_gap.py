#!/usr/bin/env python3
"""
diag_B_seas5_gap.py
SEAS5 Predictability Gap:
SEAS5가 왜 실패하는가? — EAJ 변동성 재현 능력 비교
핵심: SEAS5 ensemble spread of EAJ (pre vs post 1999)
     SEAS5 vs ERA5 Z200_EA variance ratio by period
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'; os.environ['MKL_NUM_THREADS'] = '2'; os.environ['OPENBLAS_NUM_THREADS'] = '2'
import numpy as np, xarray as xr, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings; warnings.filterwarnings('ignore')

BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
UWD_DIR = '/data1/ERA5/pressure_level/monthly_1.0/u_component_of_wind/dataset'
S5_GPH  = '/data1/C3S/monthly_pl/ECMWF/geopotential/200hPa'
S5_UWD  = '/data1/C3S/monthly_pl/ECMWF/u_component_of_wind/200hPa'
HFD_NC  = f'{BASE}/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc'
OUTD    = f'{BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/v2_seesaw/diagnostics'
os.makedirs(OUTD, exist_ok=True)
YEARS_ALL = np.arange(1982, 2024)
YEARS_S5  = np.arange(1993, 2017)   # SEAS5 hindcast
N_ALL = len(YEARS_ALL); N_S5 = len(YEARS_S5)
G = 9.80665

def sig(p): return '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'
def lwm(d2, la, lo, a, b, c, d):
    lm=(la>=a)&(la<=b); om=(lo>=c)&(lo<=d)
    sub=d2[lm,:][:,om].astype(float)
    w=np.cos(np.deg2rad(la[lm]))
    wt=np.broadcast_to(w[:,None],sub.shape).copy(); wt[np.isnan(sub)]=0.0; tw=wt.sum()
    return np.nansum(sub*wt)/tw if tw>0 else np.nan
def dt_sub(v, yrs): return v - np.polyval(np.polyfit(yrs, v, 1), yrs)

# ── Load ERA5 Z200, U200 (JA, all years) ────────────────────────────────────
print('Loading ERA5 Z200 + U200 (1982-2023)...')
z200_era=[]; u200_era=[]; lat_g=lon_g=None
for yr in YEARS_ALL:
    g2=[]; u2=[]
    for mo in [7,8]:
        dsg = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z = dsg['z'].squeeze()
        if lat_g is None: lat_g=z.latitude.values; lon_g=z.longitude.values
        lv='level' if 'level' in z.dims else 'pressure_level'
        g2.append(z.sel({lv:200}).values/G); dsg.close()
        dsu = xr.open_dataset(f'{UWD_DIR}/ERA5m_{yr}{mo:02d}.nc')
        u = dsu['u'].squeeze(); lvu='level' if 'level' in u.dims else 'pressure_level'
        u2.append(u.sel({lvu:200}).values); dsu.close()
    z200_era.append(np.mean(g2,0)); u200_era.append(np.mean(u2,0))
z200_era=np.array(z200_era); u200_era=np.array(u200_era)
print('  done.')

# ── Load SEAS5 Z200 + U200 (May-init, JA target) ────────────────────────────
print('Loading SEAS5 Z200 + U200 (1993-2016, 25 members)...')
N_MEM = 25
z200_s5 = np.zeros((N_S5, N_MEM, len(lat_g), len(lon_g)))   # ensemble
u200_s5 = np.zeros((N_S5, N_MEM, len(lat_g), len(lon_g)))
lat_s5=lon_s5=None
for yi, yr in enumerate(YEARS_S5):
    gz=[]; uz=[]
    for mo in [7,8]:
        f_g = f'{S5_GPH}/C3S_MON_ECMWF_SEAS5_i{yr}05_t{yr}{mo:02d}_geopotential_200hPa.nc'
        f_u = f'{S5_UWD}/C3S_MON_ECMWF_SEAS5_i{yr}05_t{yr}{mo:02d}_u_component_of_wind_200hPa.nc'
        dsg5 = xr.open_dataset(f_g); dsu5 = xr.open_dataset(f_u)
        if lat_s5 is None:
            lat_s5=dsg5.latitude.values; lon_s5=dsg5.longitude.values
        g_arr = dsg5['z'].values.squeeze()/G   # (member, lat, lon)
        u_arr = dsu5['u'].values.squeeze()
        gz.append(g_arr); uz.append(u_arr)
        dsg5.close(); dsu5.close()
    # JA mean for each member
    g_ja = np.mean(gz, 0); u_ja = np.mean(uz, 0)
    # interpolate to ERA5 grid if needed
    if g_ja.shape[-2:] != (len(lat_g), len(lon_g)):
        from scipy.interpolate import RegularGridInterpolator
        # SEAS5 is 1° → ERA5 is 1°, but different start; use nearest
        for mem in range(N_MEM):
            interp_g = RegularGridInterpolator((lat_s5[::-1], lon_s5), g_ja[mem][::-1], method='linear',
                                                bounds_error=False, fill_value=np.nan)
            interp_u = RegularGridInterpolator((lat_s5[::-1], lon_s5), u_ja[mem][::-1], method='linear',
                                                bounds_error=False, fill_value=np.nan)
            pts = np.array([(la,lo) for la in lat_g for lo in lon_g])
            z200_s5[yi,mem] = interp_g(pts).reshape(len(lat_g),len(lon_g))
            u200_s5[yi,mem] = interp_u(pts).reshape(len(lat_g),len(lon_g))
    else:
        z200_s5[yi] = g_ja; u200_s5[yi] = u_ja
    if yr % 5 == 0: print(f'  {yr}', end=' ', flush=True)
print('\n  done.')

# ── Indices ───────────────────────────────────────────────────────────────────
KJ_BOX=(36,50,116,136); EA_BOX=(24,36,111,131)
EAJ_BOX=(38.5,44.5,90,123); WPJ_BOX=(30,40,130,170)

def idx_era(field, box):
    return np.array([lwm(field[i],lat_g,lon_g,*box) for i in range(N_ALL)])
def idx_s5(field, box):
    """Returns (N_S5, N_MEM) array"""
    out=np.zeros((N_S5,N_MEM))
    for yi in range(N_S5):
        for mi in range(N_MEM):
            out[yi,mi] = lwm(field[yi,mi],lat_g,lon_g,*box)
    return out

z200kj_era = idx_era(z200_era, KJ_BOX)
z200ea_era = idx_era(z200_era, EA_BOX)
eaj_era    = idx_era(u200_era, EAJ_BOX)

z200kj_s5  = idx_s5(z200_s5, KJ_BOX)   # (N_S5, N_MEM)
z200ea_s5  = idx_s5(z200_s5, EA_BOX)
eaj_s5     = idx_s5(u200_s5, EAJ_BOX)

# ERA5 subset for S5 years
s5_mask = np.isin(YEARS_ALL, YEARS_S5)
z200kj_era_s5 = z200kj_era[s5_mask]; z200ea_era_s5 = z200ea_era[s5_mask]
eaj_era_s5    = eaj_era[s5_mask]

# ── HFD for S5 years ──────────────────────────────────────────────────────────
ds=xr.open_dataset(HFD_NC); hfd=ds['HFD']
lat_h=ds['lat'].values; lon_h=ds['lon'].values
lon360=np.where(lon_h<0,lon_h+360,lon_h)
times=pd.DatetimeIndex(ds['time'].values); yrs_h=times.year; mos_h=times.month
def hfd_annual(la_s,la_n,lo_w,lo_e, target_years):
    lm=(lat_h>=la_s)&(lat_h<=la_n); om=(lon360>=lo_w)&(lon360<=lo_e)
    w=np.cos(np.deg2rad(lat_h[lm])); out=[]
    for yr in target_years:
        mask=(yrs_h==yr)&((mos_h==7)|(mos_h==8))
        arr=hfd.isel(time=mask).values; sub=arr[:,lm,:][:,:,om].astype(float)
        wt=np.broadcast_to(w[None,:,None],sub.shape).copy(); wt[np.isnan(sub)]=0.0
        tw=float(wt.sum()); out.append(float(np.nansum(sub*wt)/tw) if tw>0 else np.nan)
    return np.array(out)
hfd_kj_s5  = hfd_annual(33,45,126,146, YEARS_S5)
hfd_sec_s5 = hfd_annual(20,35,95,122,  YEARS_S5)
ds.close()

# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*65)
print('PART B: SEAS5 PREDICTABILITY GAP')
print('='*65)

# Period split
BREAK = 1999
pre_mask_s5  = YEARS_S5 <= BREAK
post_mask_s5 = YEARS_S5 >  BREAK

# 1) EAJ spread: SEAS5 ensemble std vs ERA5 interannual std
s5_eaj_ensmean = eaj_s5.mean(axis=1)      # ensemble mean per year
s5_eaj_ensstd  = eaj_s5.std(axis=1, ddof=1)  # ensemble spread per year

print('\n--- EAJ std: ERA5 vs SEAS5 ensemble mean ---')
print('  [ERA5 interannual std]')
for msk, lbl in [(pre_mask_s5, f'Pre-{BREAK}'), (post_mask_s5, f'Post-{BREAK}')]:
    v = eaj_era_s5[msk]
    print(f'    {lbl}: std={np.std(v,ddof=1):.3f} m/s  mean={np.mean(v):+.3f}')
print('  [SEAS5 ensemble mean std]')
for msk, lbl in [(pre_mask_s5, f'Pre-{BREAK}'), (post_mask_s5, f'Post-{BREAK}')]:
    v = s5_eaj_ensmean[msk]
    print(f'    {lbl}: std={np.std(v,ddof=1):.3f} m/s  mean={np.mean(v):+.3f}')
print('  [SEAS5 ensemble spread (mean std across members)]')
for msk, lbl in [(pre_mask_s5, f'Pre-{BREAK}'), (post_mask_s5, f'Post-{BREAK}')]:
    v = s5_eaj_ensstd[msk]
    print(f'    {lbl}: mean_spread={np.mean(v):.3f} m/s')

# 2) Z200_EA variance ratio SEAS5/ERA5
s5_z200ea_ensmean = z200ea_s5.mean(axis=1)
print('\n--- Z200_EA std: ERA5 vs SEAS5 ensemble mean ---')
for msk, lbl in [(pre_mask_s5, f'Pre-{BREAK}'), (post_mask_s5, f'Post-{BREAK}')]:
    era_std  = np.std(z200ea_era_s5[msk], ddof=1)
    s5_std   = np.std(s5_z200ea_ensmean[msk], ddof=1)
    ratio    = s5_std / era_std
    print(f'    {lbl}: ERA5_std={era_std:.2f}m  S5_std={s5_std:.2f}m  ratio={ratio:.2f}')

# 3) Skill: SEAS5 ensemble mean vs ERA5 correlation
print('\n--- SEAS5 예측 스킬 (ensemble mean vs ERA5, 1993-2016) ---')
for name, s5_v, era_v in [
    ('EAJ',      s5_eaj_ensmean, eaj_era_s5),
    ('Z200_EA',  s5_z200ea_ensmean, z200ea_era_s5),
    ('Z200_KJ',  z200kj_s5.mean(1), z200kj_era_s5),
]:
    r,p = stats.pearsonr(dt_sub(s5_v,YEARS_S5), dt_sub(era_v,YEARS_S5))
    r_pre,p_pre   = stats.pearsonr(dt_sub(s5_v[pre_mask_s5],YEARS_S5[pre_mask_s5]),
                                   dt_sub(era_v[pre_mask_s5],YEARS_S5[pre_mask_s5]))
    r_post,p_post = stats.pearsonr(dt_sub(s5_v[post_mask_s5],YEARS_S5[post_mask_s5]),
                                   dt_sub(era_v[post_mask_s5],YEARS_S5[post_mask_s5]))
    print(f'  r(S5,ERA5)_{name}: all={r:+.3f}{sig(p)}  pre={r_pre:+.3f}{sig(p_pre)}  post={r_post:+.3f}{sig(p_post)}')

# 4) Direct HFD prediction: SEAS5 Z200_EA → HFD
print('\n--- SEAS5 Z200 → HFD 직접 예측 스킬 ---')
for name, s5_z, hfd_v in [
    ('Z200_KJ→KJ_HFD', z200kj_s5.mean(1), hfd_kj_s5),
    ('Z200_EA→SEC_HFD', s5_z200ea_ensmean, hfd_sec_s5),
]:
    r,p = stats.pearsonr(dt_sub(s5_z,YEARS_S5), dt_sub(hfd_v,YEARS_S5))
    r_pre,p_pre   = stats.pearsonr(dt_sub(s5_z[pre_mask_s5],YEARS_S5[pre_mask_s5]),
                                   dt_sub(hfd_v[pre_mask_s5],YEARS_S5[pre_mask_s5]))
    r_post,p_post = stats.pearsonr(dt_sub(s5_z[post_mask_s5],YEARS_S5[post_mask_s5]),
                                   dt_sub(hfd_v[post_mask_s5],YEARS_S5[post_mask_s5]))
    print(f'  SEAS5_{name}: all={r:+.3f}{sig(p)}  pre={r_pre:+.3f}{sig(p_pre)}  post={r_post:+.3f}{sig(p_post)}')

# ── FIGURE ────────────────────────────────────────────────────────────────────
fig,axes = plt.subplots(2,2, figsize=(160/25.4, 150/25.4), tight_layout=True)

def sp(ax): ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False); ax.tick_params(labelsize=8.5)

# (a) EAJ time series: ERA5 vs SEAS5 ensemble mean + spread
ax=axes[0,0]; sp(ax)
ax.fill_between(YEARS_S5, s5_eaj_ensmean - s5_eaj_ensstd,
                s5_eaj_ensmean + s5_eaj_ensstd, color='#FDAE61', alpha=0.4, label='SEAS5 ±1σ spread')
ax.plot(YEARS_S5, s5_eaj_ensmean, 'o-', color='#F46D43', lw=1.5, ms=4, label='SEAS5 ensemble mean')
ax.plot(YEARS_ALL[s5_mask], eaj_era_s5, 's--', color='#1A1A2E', lw=1.8, ms=4, label='ERA5 (truth)')
ax.axvline(BREAK, color='gray', lw=1, ls='--', alpha=0.7)
ax.set_ylabel('U200 EAJ (m/s)', fontsize=9); ax.legend(fontsize=7.5, loc='upper right')
ax.set_title('(a) EAJ속도: ERA5 vs SEAS5', fontsize=10, fontweight='bold', loc='left')

# (b) EAJ variance by period: violin/boxplot
ax=axes[0,1]; sp(ax)
pre_era  = eaj_era_s5[pre_mask_s5];  post_era  = eaj_era_s5[post_mask_s5]
pre_s5   = s5_eaj_ensmean[pre_mask_s5]; post_s5 = s5_eaj_ensmean[post_mask_s5]
parts = ax.violinplot([pre_era, post_era], positions=[1,3], widths=0.7, showmedians=True)
for pc in parts['bodies']: pc.set_facecolor('#1A6FAF'); pc.set_alpha(0.6)
parts2 = ax.violinplot([pre_s5, post_s5], positions=[1.8,3.8], widths=0.7, showmedians=True)
for pc in parts2['bodies']: pc.set_facecolor('#F46D43'); pc.set_alpha(0.6)
ax.set_xticks([1.4, 3.4]); ax.set_xticklabels([f'Pre-{BREAK}', f'Post-{BREAK}'], fontsize=9)
ax.set_ylabel('EAJ speed (m/s)', fontsize=9)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(fc='#1A6FAF',alpha=0.6,label='ERA5'),Patch(fc='#F46D43',alpha=0.6,label='SEAS5')],
          fontsize=8, loc='upper left')
ax.set_title('(b) EAJ 변동성: ERA5 vs SEAS5', fontsize=10, fontweight='bold', loc='left')

# (c) SEAS5 vs ERA5 Z200_EA scatter (pre vs post colored)
ax=axes[1,0]; sp(ax)
ax.scatter(dt_sub(s5_z200ea_ensmean[pre_mask_s5],YEARS_S5[pre_mask_s5]),
           dt_sub(z200ea_era_s5[pre_mask_s5],YEARS_S5[pre_mask_s5]),
           c='#4393C3', s=35, label=f'Pre-{BREAK}', zorder=3, edgecolors='k', lw=0.3)
ax.scatter(dt_sub(s5_z200ea_ensmean[post_mask_s5],YEARS_S5[post_mask_s5]),
           dt_sub(z200ea_era_s5[post_mask_s5],YEARS_S5[post_mask_s5]),
           c='#D6604D', s=35, label=f'Post-{BREAK}', zorder=3, edgecolors='k', lw=0.3, marker='s')
r_all,p_all = stats.pearsonr(dt_sub(s5_z200ea_ensmean,YEARS_S5), dt_sub(z200ea_era_s5,YEARS_S5))
ax.set_xlabel('SEAS5 Z200_EA (m)', fontsize=9); ax.set_ylabel('ERA5 Z200_EA (m)', fontsize=9)
ax.axhline(0,color='k',lw=0.5); ax.axvline(0,color='k',lw=0.5)
ax.text(0.97,0.05,f'r={r_all:+.3f}{sig(p_all)}',transform=ax.transAxes,ha='right',fontsize=9,fontweight='bold')
ax.legend(fontsize=8); ax.set_title('(c) SEAS5 vs ERA5: Z200_EA', fontsize=10, fontweight='bold', loc='left')

# (d) Skill comparison: statistical vs SEAS5 by period (bar)
ax=axes[1,1]; sp(ax); ax.axhline(0,color='k',lw=0.5)
cats = [f'Pre-{BREAK}\nStat.model', f'Post-{BREAK}\nStat.model', f'Pre-{BREAK}\nSEAS5', f'Post-{BREAK}\nSEAS5']
# Statistical model skill = r(ERA5_Z200_EA, ERA5_HFD_SEC) by period using ERA5 subset matching S5 years
r_stat_pre,_ = stats.pearsonr(dt_sub(z200ea_era_s5[pre_mask_s5],YEARS_S5[pre_mask_s5]),
                               dt_sub(hfd_sec_s5[pre_mask_s5],YEARS_S5[pre_mask_s5]))
r_stat_post,_ = stats.pearsonr(dt_sub(z200ea_era_s5[post_mask_s5],YEARS_S5[post_mask_s5]),
                                dt_sub(hfd_sec_s5[post_mask_s5],YEARS_S5[post_mask_s5]))
r_s5_pre,_  = stats.pearsonr(dt_sub(s5_z200ea_ensmean[pre_mask_s5],YEARS_S5[pre_mask_s5]),
                               dt_sub(hfd_sec_s5[pre_mask_s5],YEARS_S5[pre_mask_s5]))
r_s5_post,_ = stats.pearsonr(dt_sub(s5_z200ea_ensmean[post_mask_s5],YEARS_S5[post_mask_s5]),
                               dt_sub(hfd_sec_s5[post_mask_s5],YEARS_S5[post_mask_s5]))
vals=[r_stat_pre,r_stat_post,r_s5_pre,r_s5_post]
cols=['#4393C3','#D6604D','#4393C3','#D6604D']
bars = ax.bar(cats, vals, color=cols, edgecolor='k', lw=0.5,
              hatch=['','','//','//']*1, alpha=0.85)
for b,v in zip(bars,vals):
    ax.text(b.get_x()+b.get_width()/2, v+0.02 if v>=0 else v-0.06,
            f'{v:+.2f}', ha='center', fontsize=8.5, fontweight='bold')
ax.set_ylabel('r (Z200_EA → SEC_HFD)', fontsize=9)
ax.set_title('(d) 통계모델 vs SEAS5 예측 스킬 (SEC)', fontsize=10, fontweight='bold', loc='left')
ax.tick_params(axis='x', labelsize=8)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(fc='gray',alpha=0.6,label='Statistical'),Patch(fc='gray',hatch='//',alpha=0.6,label='SEAS5')],fontsize=8)

fig.suptitle('SEAS5 Predictability Gap: EAJ Variability Underestimation (1993–2016)',
             fontsize=11, fontweight='bold')
plt.savefig(f'{OUTD}/diag_B_seas5_gap.png', dpi=180, bbox_inches='tight')
print(f'\nSAVED diag_B_seas5_gap.png')
print('DONE B')
