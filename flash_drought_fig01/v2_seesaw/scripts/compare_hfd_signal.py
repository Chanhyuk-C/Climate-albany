"""
HFD 방법 비교: Original (For_Satellite RZ) vs Qing_relax
Fig2, 3, 4의 핵심 신호 강도 비교
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
import xarray as xr
import pandas as pd
from scipy import stats
from eofs.standard import Eof

BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
GPH_DIR = "/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset"

HFD_ORIG = (BASE + "/003.Heatwave_Prcp/000.data/02.For_Satellite/"
            "ERA5-land_RZ_pentad_Flash_drought_19802025.nc")
HFD_QING = (BASE + "/002.Percentile/004.Qing_relax/"
            "HFD_ERA5-land_RootSM_19822023.nc")

# 공통 기간 1982-2023
YEAR0, YEAR1 = 1982, 2023
YEARS = np.arange(YEAR0, YEAR1 + 1)


# ── 유틸 ──────────────────────────────────────────────────────────────────────
def detrend(years, x):
    sl, ic = np.polyfit(years, x, 1)
    return x - (sl * years + ic)

def dt(x): return detrend(YEARS, np.array(x))

def lwm(field, lat, lon, la_s, la_n, lo_w, lo_e):
    """위도 가중 면적 평균."""
    mla = (lat >= la_s) & (lat <= la_n)
    mlo = (lon >= lo_w) & (lon <= lo_e)
    sub = field[np.ix_(mla, mlo)]
    w   = np.cos(np.deg2rad(lat[mla]))
    w2d = np.broadcast_to(w[:, None], sub.shape)
    return float(np.sum(sub * w2d) / np.sum(w2d))

def loyo(x, y):
    """Leave-one-year-out 상관."""
    n = len(x); preds = np.empty(n)
    for i in range(n):
        idx = np.delete(np.arange(n), i)
        sl, ic = np.polyfit(x[idx], y[idx], 1)
        preds[i] = sl * x[i] + ic
    return stats.pearsonr(preds, y)

def sig_label(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    if p < 0.10:  return "†"
    return ""


# ── 1. HFD 인덱스 계산 ─────────────────────────────────────────────────────
def get_hfd_indices(path, varname, year0=YEAR0, year1=YEAR1):
    ds   = xr.open_dataset(path)
    da   = ds[varname].sel(time=slice(f"{year0}-01-01", f"{year1}-12-31"))
    t    = pd.DatetimeIndex(da.time.values)
    ja   = da.isel(time=(t.month >= 7) & (t.month <= 8))
    t_ja = pd.DatetimeIndex(ja.time.values)
    lat  = ja.lat.values
    lon  = ja.lon.values

    kj_freq, sec_freq = [], []
    for yr in range(year0, year1 + 1):
        sl = ja.isel(time=t_ja.year == yr).values.astype(float)
        if sl.shape[0] == 0:
            kj_freq.append(np.nan); sec_freq.append(np.nan); continue

        # onset counting (0→1 transitions)
        prev = np.zeros(sl.shape[1:], dtype=float)
        cnt  = np.zeros(sl.shape[1:], dtype=float)
        for s in sl:
            onset = (s > 0) & (prev == 0)
            cnt  += onset
            prev  = s

        # KJ = average of Japan + Korea sub-boxes
        kj_freq.append(0.5 * (lwm(cnt, lat, lon, 30, 45, 130, 145) +
                               lwm(cnt, lat, lon, 33, 43, 125, 132)))
        sec_freq.append(lwm(cnt, lat, lon, 20, 35, 95, 122))
    ds.close()
    return np.array(kj_freq), np.array(sec_freq)

print("Loading HFD indices...", flush=True)
kj_orig,  sec_orig  = get_hfd_indices(HFD_ORIG, "HFD")
kj_qing,  sec_qing  = get_hfd_indices(HFD_QING, "duration")

print(f"  Original  KJ  mean={kj_orig.mean():.4f}  SEC mean={sec_orig.mean():.4f}")
print(f"  Qing_relax KJ mean={kj_qing.mean():.4f}  SEC mean={sec_qing.mean():.4f}")
print()


# ── 2. Z200 JA 평균 로드 ──────────────────────────────────────────────────
print("Loading Z200/Z500...", flush=True)
gph200_JA, gph500_JA = [], []
for yr in YEARS:
    g2, g5 = [], []
    for mo in [7, 8]:
        ds = xr.open_dataset(f"{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc")
        g2.append(ds["z"].sel(level=200).isel(time=0).values / 9.80665)
        g5.append(ds["z"].sel(level=500).isel(time=0).values / 9.80665)
        if yr == YEARS[0] and mo == 7:
            lat_g = ds["latitude"].values
            lon_g = ds["longitude"].values
        ds.close()
    gph200_JA.append(np.mean(g2, axis=0))
    gph500_JA.append(np.mean(g5, axis=0))
gph200_JA = np.array(gph200_JA)
gph500_JA = np.array(gph500_JA)

# Z200 지역 인덱스
z200kj = np.array([lwm(gph200_JA[i], lat_g, lon_g, 36, 50, 116, 136) for i in range(len(YEARS))])
z200ea = np.array([lwm(gph200_JA[i], lat_g, lon_g, 24, 36, 111, 131) for i in range(len(YEARS))])

# Z500 EOF (Fig4용 - Eurasia 도메인)
lat_eof = (lat_g >= 20) & (lat_g <= 70)
lon_eof = (lon_g >= 0)  & (lon_g <= 150)
z500_field = gph500_JA[:, lat_eof, :][:, :, lon_eof]
lat_e = lat_g[lat_eof]
z500_dt = np.full_like(z500_field, np.nan)
for ii in range(z500_field.shape[1]):
    for jj in range(z500_field.shape[2]):
        v = z500_field[:, ii, jj]
        if np.all(np.isfinite(v)):
            z500_dt[:, ii, jj] = detrend(YEARS, v)
z500_w    = z500_dt * np.sqrt(np.cos(np.deg2rad(lat_e)))[None, :, None]
nyr       = len(YEARS)
z500_flat = z500_w.reshape(nyr, -1)
ok_eof    = np.all(np.isfinite(z500_flat), 0)
solver    = Eof(z500_flat[:, ok_eof])
pc1 = solver.pcs(npcs=2, pcscaling=1)[:, 0]
pc2 = solver.pcs(npcs=2, pcscaling=1)[:, 1]
# sign: PC1 → KJ+, PC2 → EA+
if stats.pearsonr(pc1, dt(z200kj))[0] < 0: pc1 = -pc1
if stats.pearsonr(pc2, dt(z200ea))[0] < 0: pc2 = -pc2
var_frac = solver.varianceFraction(neigs=2)
print(f"  Z500 EOF1 var={var_frac[0]*100:.1f}%  EOF2 var={var_frac[1]*100:.1f}%")
print()


# ── 3. Fig3 신호 비교: Z200 vs HFD ──────────────────────────────────────
print("=" * 60)
print("Fig3: Z200 → HFD  (Pearson r, LOYO r)")
print("=" * 60)
for label, kj, sec in [("Original  ", kj_orig, sec_orig),
                        ("Qing_relax", kj_qing, sec_qing)]:
    r_kj,  p_kj  = stats.pearsonr(dt(z200kj), dt(kj))
    r_ea,  p_ea  = stats.pearsonr(dt(z200ea), dt(sec))
    lo_kj, pl_kj = loyo(dt(z200kj), dt(kj))
    lo_ea, pl_ea = loyo(dt(z200ea), dt(sec))
    print(f"[{label}]")
    print(f"  r(Z200_KJ, KJ_HFD)  = {r_kj:+.3f}{sig_label(p_kj)}"
          f"   LOYO = {lo_kj:+.3f}{sig_label(pl_kj)}")
    print(f"  r(Z200_EA, SEC_HFD) = {r_ea:+.3f}{sig_label(p_ea)}"
          f"   LOYO = {lo_ea:+.3f}{sig_label(pl_ea)}")
    print()


# ── 4. Fig4 신호 비교: Z500_PC → HFD ─────────────────────────────────────
print("=" * 60)
print("Fig4: Z500_PC → HFD  (LOYO r)")
print("=" * 60)
for label, kj, sec in [("Original  ", kj_orig, sec_orig),
                        ("Qing_relax", kj_qing, sec_qing)]:
    lo1_kj, pl1_kj = loyo(pc1, dt(kj))
    lo2_ea, pl2_ea = loyo(pc2, dt(sec))
    print(f"[{label}]")
    print(f"  PC1 → KJ_HFD  LOYO r = {lo1_kj:+.3f}{sig_label(pl1_kj)}")
    print(f"  PC2 → SEC_HFD LOYO r = {lo2_ea:+.3f}{sig_label(pl2_ea)}")
    print()


# ── 5. Fig2 신호 비교: 편상관 (partial corr) ─────────────────────────────
print("=" * 60)
print("Fig2: Partial correlation  Z500 ↔ HFD")
print("=" * 60)

def pcorr(x, y, z):
    """r(x,y | z)"""
    def res(a, b):
        sl, ic = np.polyfit(b, a, 1)
        return a - (sl * b + ic)
    return stats.pearsonr(res(x, z), res(y, z))

# Z500 KJ/EA 인덱스 (Fig2)
z500kj = np.array([lwm(gph500_JA[i], lat_g, lon_g, 36, 50, 116, 136) for i in range(len(YEARS))])
z500ea = np.array([lwm(gph500_JA[i], lat_g, lon_g, 24, 36, 111, 131) for i in range(len(YEARS))])
kj_raw = dt(z500kj); ea_raw = dt(z500ea)

for label, kj, sec in [("Original  ", kj_orig, sec_orig),
                        ("Qing_relax", kj_qing, sec_qing)]:
    own_kj_r, own_kj_p = pcorr(kj_raw, dt(kj),  ea_raw)
    own_ea_r, own_ea_p = pcorr(ea_raw, dt(sec),  kj_raw)
    crs_kj_r, crs_kj_p = pcorr(kj_raw, dt(sec), ea_raw)
    crs_ea_r, crs_ea_p = pcorr(ea_raw, dt(kj),  kj_raw)
    print(f"[{label}]")
    print(f"  Z500_KJ ~ KJ_HFD  | EA : r={own_kj_r:+.3f}{sig_label(own_kj_p)}")
    print(f"  Z500_EA ~ SEC_HFD | KJ : r={own_ea_r:+.3f}{sig_label(own_ea_p)}")
    print(f"  Z500_KJ ~ SEC_HFD | EA : r={crs_kj_r:+.3f}{sig_label(crs_kj_p)}  (cross)")
    print(f"  Z500_EA ~ KJ_HFD  | KJ : r={crs_ea_r:+.3f}{sig_label(crs_ea_p)}  (cross)")
    print()

print("Done.", flush=True)
