import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

"""
CHI Supplementary Analyses
  A) VPD decomposition: T-driven (Clausius-Clapeyron) vs. humidity change
  B) Spring LAI/ET feedback: MAM precursor -> JA CHI intensity
  C) 2022 unprecedented case: spatial anomaly maps
"""

import numpy as np
import pandas as pd
import netCDF4 as nc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pathlib import Path
from scipy import stats
from scipy.stats import theilslopes
from matplotlib.lines import Line2D
import warnings
warnings.filterwarnings('ignore')

def nc_to_np(var):
    """Convert netCDF4 variable (possibly masked) to float32 ndarray with NaN."""
    arr = var[:]
    if hasattr(arr, 'filled'):
        arr = arr.filled(np.nan)
    return np.asarray(arr, dtype=np.float32)

# ── paths ────────────────────────────────────────────────────────────────────
BASE    = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought")
QUAL    = BASE / "004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"

HFD_FILE   = BASE / "003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc"
SM_FILE    = Path("/data1/backup/ChanhyukChoi/005.ERA5-land/pentad/ERA5-Land_swvl_pentad_19802025.nc")
VPD_FILE   = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/00.OBS/Daily_Soilmoisture/06.NoahMP/Make_pentad_for_DL/ERA5_INPUT_pentad_19802025.nc")
LAI_HV_DIR = Path("/data1/ERA5/land_level/monthly_0.1/leaf_area_index_high_vegetation/dataset")
LAI_LV_DIR = Path("/data1/ERA5/land_level/monthly_0.1/leaf_area_index_low_vegetation/dataset")
SLHF_DIR   = Path("/data1/ERA5/land_level/monthly_0.1/surface_latent_heat_flux/dataset")

OUT_FIG     = QUAL / "Fig_CHI_VPD_Spring_2022.png"
OUT_PDF     = QUAL / "Fig_CHI_VPD_Spring_2022.pdf"
SCATTER_FIG = QUAL / "Fig_CHI_SpringET_CHI_scatter.png"
CHI_CSV     = QUAL / "chi_unprecedented_events.csv"

YEARS   = np.arange(1982, 2026)
NY      = len(YEARS)
LAT_MIN, LAT_MAX = 15.0, 65.0
LON_MIN, LON_MAX = 65.0, 150.0

REGIONS = {
    "Mongolia":    (40, 55,  90, 120),
    "S.China":     (20, 35, 105, 125),
    "Korea-Japan": (30, 45, 125, 145),
}
REG_COLORS = {"Mongolia": "#d62728", "S.China": "#ff7f0e", "Korea-Japan": "#1f77b4"}


# ── helpers ──────────────────────────────────────────────────────────────────
def area_wt_mean(arr3d, lats, lons, lat_range, lon_range, land=None):
    iy = np.where((lats >= lat_range[0]) & (lats <= lat_range[1]))[0]
    ix = np.where((lons >= lon_range[0]) & (lons <= lon_range[1]))[0]
    sub = arr3d[:, iy[:, None], ix[None, :]]
    w   = np.cos(np.deg2rad(lats[iy]))[:, None]
    if land is not None:
        lsub = land[iy[:, None], ix[None, :]]
        w = w * lsub
    w = np.where(np.isfinite(sub), w, np.nan)
    with np.errstate(invalid='ignore'):
        return np.nansum(sub * w, axis=(1, 2)) / np.nansum(w, axis=(1, 2))


def sen_mk(x, years=None):
    if years is None:
        years = YEARS
    years = np.asarray(years)
    x     = np.asarray(x, dtype=float)
    valid = np.isfinite(x)
    if valid.sum() < 5:
        return np.nan, np.nan
    yv, xv = years[valid], x[valid]
    try:
        slope = theilslopes(xv, yv)[0] * 10
    except Exception:
        return np.nan, np.nan
    n = len(xv)
    s = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            s += np.sign(xv[j] - xv[i])
    var_s = n * (n - 1) * (2 * n + 5) / 18
    z = (s - 1) / np.sqrt(var_s) if s > 0 else ((s + 1) / np.sqrt(var_s) if s < 0 else 0.0)
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return slope, p


def es_magnus(T_K):
    """Saturation vapour pressure (hPa) by Magnus formula; T_K in Kelvin."""
    T_C = np.asarray(T_K, dtype=float)  # Tair is already in Celsius
    # Guard: only valid for T_C in [-60, 60]
    T_C = np.clip(T_C, -60.0, 60.0)
    return 6.1078 * np.exp(17.27 * T_C / (T_C + 237.3))


def des_dT_magnus(T_K):
    """d(es)/dT in hPa/K."""
    T_C = np.asarray(T_K, dtype=float)  # Tair is already in Celsius
    T_C = np.clip(T_C, -60.0, 60.0)
    es  = es_magnus(T_K)
    return es * 17.27 * 237.3 / (T_C + 237.3) ** 2


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
print("[1/6] Loading HFD, SM, VPD, Tair, Qair ...")

with nc.Dataset(HFD_FILE) as d:
    lats_h    = np.asarray(d.variables['lat'][:])
    lons_h    = np.asarray(d.variables['lon'][:])
    times_raw = nc.num2date(d.variables['time'][:], d.variables['time'].units)

times_hfd = pd.DatetimeIndex([pd.Timestamp(t.year, t.month, t.day) for t in times_raw])
mask_ja   = (times_hfd.month >= 7) & (times_hfd.month <= 8)
iy_ea     = np.where((lats_h >= LAT_MIN) & (lats_h <= LAT_MAX))[0]
ix_ea     = np.where((lons_h >= LON_MIN) & (lons_h <= LON_MAX))[0]
lats_ea   = lats_h[iy_ea]
lons_ea   = lons_h[ix_ea]
times_ja  = times_hfd[mask_ja]
years_ja  = np.array([t.year for t in times_ja])

# SM (may start earlier than 1982 → use SM-specific year array)
with nc.Dataset(SM_FILE) as d:
    lats_s   = np.asarray(d.variables['lat'][:])
    lons_s   = np.asarray(d.variables['lon'][:])
    sm_times_raw = nc.num2date(d.variables['time'][:], d.variables['time'].units)
    sm_full  = nc_to_np(d.variables['swvl1'])   # float32 with NaN

times_sm   = pd.DatetimeIndex([pd.Timestamp(t.year, t.month, t.day) for t in sm_times_raw])
mask_sm_ja = (times_sm.month >= 7) & (times_sm.month <= 8)
sm_ja      = sm_full[mask_sm_ja][:, iy_ea[:, None], ix_ea[None, :]]
years_sm_ja = np.array([t.year for t in times_sm[mask_sm_ja]])

print("   Loading VPD/Tair/Qair ...")
with nc.Dataset(VPD_FILE) as d:
    lats_v      = np.asarray(d.variables['lat'][:])
    lons_v      = np.asarray(d.variables['lon'][:])
    times_vpd_raw = nc.num2date(d.variables['time'][:], d.variables['time'].units)
    vpd_full    = nc_to_np(d.variables['VPD'])      # hPa
    tair_full   = nc_to_np(d.variables['Tair'])     # K
    qair_full   = nc_to_np(d.variables['Qair'])     # kg/kg
    psurf_full  = nc_to_np(d.variables['PSurf'])    # Pa

times_vpd = pd.DatetimeIndex([pd.Timestamp(t.year, t.month, t.day) for t in times_vpd_raw])
vpd_ns    = times_vpd.astype(np.int64)
hfd_ns    = times_ja.astype(np.int64)
idx_nn    = np.clip(np.searchsorted(vpd_ns, hfd_ns, side='left'), 0, len(vpd_ns) - 1)
idx_m1    = np.clip(idx_nn - 1, 0, len(vpd_ns) - 1)
idx_best  = np.where(np.abs(vpd_ns[idx_m1] - hfd_ns) < np.abs(vpd_ns[idx_nn] - hfd_ns),
                     idx_m1, idx_nn)

iy_v      = np.where((lats_v >= LAT_MIN) & (lats_v <= LAT_MAX))[0]
ix_v      = np.where((lons_v >= LON_MIN) & (lons_v <= LON_MAX))[0]
lats_v_ea = lats_v[iy_v]
lons_v_ea = lons_v[ix_v]

vpd_ja    = vpd_full [idx_best][:, iy_v[:, None], ix_v[None, :]]
tair_ja   = tair_full[idx_best][:, iy_v[:, None], ix_v[None, :]]
qair_ja   = qair_full[idx_best][:, iy_v[:, None], ix_v[None, :]]
psurf_ja  = psurf_full[idx_best][:, iy_v[:, None], ix_v[None, :]]

# Guard Tair: remove physically impossible values before des/dT
tair_ja = np.where((tair_ja > -60) & (tair_ja < 80), tair_ja, np.nan)

# ─────────────────────────────────────────────────────────────────────────────
# 2. VPD DECOMPOSITION
# ─────────────────────────────────────────────────────────────────────────────
print("[2/6] VPD decomposition ...")

eps      = 0.622
ea_ja    = qair_ja * psurf_ja / (eps + qair_ja)  # hPa (PSurf already in hPa)    # hPa
desdt_ja = des_dT_magnus(tair_ja)                           # hPa/K (well-bounded now)

nly_v, nlx_v = vpd_ja.shape[1], vpd_ja.shape[2]
vpd_ann   = np.full((NY, nly_v, nlx_v), np.nan, dtype=np.float32)
tair_ann  = np.full((NY, nly_v, nlx_v), np.nan, dtype=np.float32)
ea_ann    = np.full((NY, nly_v, nlx_v), np.nan, dtype=np.float32)
desdt_ann = np.full((NY, nly_v, nlx_v), np.nan, dtype=np.float32)

for iy2, yr in enumerate(YEARS):
    msk = years_ja == yr
    if not msk.any():
        continue
    vpd_ann [iy2] = np.nanmean(vpd_ja [msk], axis=0)
    tair_ann[iy2] = np.nanmean(tair_ja[msk], axis=0)
    ea_ann  [iy2] = np.nanmean(ea_ja  [msk], axis=0)
    desdt_ann[iy2]= np.nanmean(desdt_ja[msk], axis=0)

land_v = np.any(np.isfinite(vpd_ann), axis=0)

# Regional decomposition
reg_decomp = {}
for rname, (lat_s, lat_n, lon_w, lon_e) in REGIONS.items():
    ts_vpd   = area_wt_mean(vpd_ann,   lats_v_ea, lons_v_ea, (lat_s, lat_n), (lon_w, lon_e), land_v)
    ts_tair  = area_wt_mean(tair_ann,  lats_v_ea, lons_v_ea, (lat_s, lat_n), (lon_w, lon_e), land_v)
    ts_ea    = area_wt_mean(ea_ann,    lats_v_ea, lons_v_ea, (lat_s, lat_n), (lon_w, lon_e), land_v)
    ts_desdt = area_wt_mean(desdt_ann, lats_v_ea, lons_v_ea, (lat_s, lat_n), (lon_w, lon_e), land_v)

    vpd_slope,  vpd_p  = sen_mk(ts_vpd)
    tair_slope, _      = sen_mk(ts_tair)
    ea_slope,   _      = sen_mk(ts_ea)

    valid_d    = np.isfinite(ts_desdt)
    mean_desdt = float(np.nanmean(ts_desdt[valid_d])) if valid_d.any() else np.nan

    vpd_T_component  = mean_desdt * tair_slope
    vpd_RH_component = -ea_slope
    residual         = vpd_slope - vpd_T_component - vpd_RH_component

    reg_decomp[rname] = dict(
        vpd_slope=vpd_slope, vpd_T=vpd_T_component, vpd_RH=vpd_RH_component,
        residual=residual, tair_slope=tair_slope, mean_desdt=mean_desdt,
        ts_vpd=ts_vpd, ts_tair=ts_tair, ts_ea=ts_ea,
    )
    print(f"  {rname}: VPD={vpd_slope:.3f}  T-driven={vpd_T_component:.3f}  RH-change={vpd_RH_component:.3f}  resid={residual:.3f}  desdt_mean={mean_desdt:.4f}")

# Spatial VPD decomp maps
print("   Spatial VPD decomp maps (stride=2) ...")
vpd_slope_map = np.full((nly_v, nlx_v), np.nan)
vpd_sig_map   = np.full((nly_v, nlx_v), np.nan)
vpd_T_map     = np.full((nly_v, nlx_v), np.nan)
vpd_RH_map    = np.full((nly_v, nlx_v), np.nan)

STRIDE = 2
for j in range(0, nly_v, STRIDE):
    for i in range(0, nlx_v, STRIDE):
        if not land_v[j, i]:
            continue
        xv  = np.asarray(vpd_ann[:, j, i],   dtype=float)
        xt  = np.asarray(tair_ann[:, j, i],  dtype=float)
        xe  = np.asarray(ea_ann[:, j, i],    dtype=float)
        xd  = np.asarray(desdt_ann[:, j, i], dtype=float)
        vld = np.isfinite(xv) & np.isfinite(xt)
        if vld.sum() < 15:
            continue
        try:
            slp_vpd = theilslopes(xv[vld], YEARS[vld])[0] * 10
            slp_t   = theilslopes(xt[vld], YEARS[vld])[0] * 10
            slp_e   = theilslopes(xe[vld], YEARS[vld])[0] * 10
        except Exception:
            continue
        mean_d = float(np.nanmean(xd[vld])) if np.isfinite(xd[vld]).any() else np.nan
        if not np.isfinite(mean_d):
            continue
        n2  = vld.sum(); xvv = xv[vld]
        s2  = 0
        for ii in range(n2 - 1):
            for jj in range(ii + 1, n2):
                s2 += np.sign(xvv[jj] - xvv[ii])
        vs2 = n2 * (n2 - 1) * (2 * n2 + 5) / 18
        z2  = (s2 - 1) / np.sqrt(vs2) if s2 > 0 else ((s2 + 1) / np.sqrt(vs2) if s2 < 0 else 0.0)
        p2  = 2 * (1 - stats.norm.cdf(abs(z2)))
        j1, j2 = j, min(j + STRIDE, nly_v)
        i1, i2 = i, min(i + STRIDE, nlx_v)
        vpd_slope_map[j1:j2, i1:i2] = slp_vpd
        vpd_sig_map  [j1:j2, i1:i2] = p2
        vpd_T_map    [j1:j2, i1:i2] = mean_d * slp_t
        vpd_RH_map   [j1:j2, i1:i2] = -slp_e

# ─────────────────────────────────────────────────────────────────────────────
# 3. SPRING LAI + SLHF
# ─────────────────────────────────────────────────────────────────────────────
print("[3/6] Loading spring LAI/SLHF (MAM 1982-2024) ...")

YEARS_LAI = np.arange(1982, 2025)
NY_LAI    = len(YEARS_LAI)
MAM       = [3, 4, 5]
COARSEN   = 10

with nc.Dataset(LAI_LV_DIR / "ERA5m-land_198201.nc") as d:
    lats_lai_orig = np.asarray(d.variables['latitude'][:])   # 90 -> -90
    lons_lai_orig = np.asarray(d.variables['longitude'][:])  # 0 -> 360

iy_lai = np.where((lats_lai_orig >= LAT_MIN) & (lats_lai_orig <= LAT_MAX))[0]
ix_lai = np.where((lons_lai_orig >= LON_MIN) & (lons_lai_orig <= LON_MAX))[0]
nly_l  = len(iy_lai) // COARSEN
nlx_l  = len(ix_lai) // COARSEN
lats_lai = lats_lai_orig[iy_lai][::COARSEN][:nly_l]
lons_lai = lons_lai_orig[ix_lai][::COARSEN][:nlx_l]


def load_monthly_season(directory, varname, years, months, iy_sub, ix_sub, coarsen, nly_out, nlx_out):
    out = np.full((len(years), nly_out, nlx_out), np.nan, dtype=np.float32)
    for ky, yr in enumerate(years):
        season_vals = []
        for mo in months:
            fname = directory / f"ERA5m-land_{yr:04d}{mo:02d}.nc"
            if not fname.exists():
                continue
            with nc.Dataset(fname) as d:
                raw = nc_to_np(d.variables[varname])[0,
                                iy_sub[0]:iy_sub[-1] + 1,
                                ix_sub[0]:ix_sub[-1] + 1]
            ny_r = raw.shape[0]; nx_r = raw.shape[1]
            ty   = (ny_r // coarsen) * coarsen
            tx   = (nx_r // coarsen) * coarsen
            blk  = raw[:ty, :tx].reshape(nly_out, coarsen, nlx_out, coarsen)
            blk  = np.where(blk < -1e9, np.nan, blk)
            season_vals.append(np.nanmean(blk, axis=(1, 3)))
        if season_vals:
            out[ky] = np.nanmean(season_vals, axis=0)
    return out


lai_hv_mam = load_monthly_season(LAI_HV_DIR, 'lai_hv', YEARS_LAI, MAM, iy_lai, ix_lai, COARSEN, nly_l, nlx_l)
print("   LAI_hv done")
lai_lv_mam = load_monthly_season(LAI_LV_DIR, 'lai_lv', YEARS_LAI, MAM, iy_lai, ix_lai, COARSEN, nly_l, nlx_l)
print("   LAI_lv done")
slhf_mam   = load_monthly_season(SLHF_DIR,   'slhf',   YEARS_LAI, MAM, iy_lai, ix_lai, COARSEN, nly_l, nlx_l)
print("   SLHF done")

lai_total = lai_hv_mam + lai_lv_mam           # m2/m2
et_mam    = -slhf_mam / 2.5e6 * 1000         # mm/month (Lv=2.5e6 J/kg)
land_lai  = np.any(np.isfinite(lai_total), axis=0)

print("   LAI/ET trend maps ...")
lai_slope_map = np.full((nly_l, nlx_l), np.nan)
et_slope_map  = np.full((nly_l, nlx_l), np.nan)
et_sig_map    = np.full((nly_l, nlx_l), np.nan)

for j in range(nly_l):
    for i in range(nlx_l):
        if not land_lai[j, i]:
            continue
        xl  = np.asarray(lai_total[:, j, i], dtype=float)
        xe2 = np.asarray(et_mam   [:, j, i], dtype=float)
        vl  = np.isfinite(xl)
        if vl.sum() >= 15:
            try:
                lai_slope_map[j, i] = theilslopes(xl[vl], YEARS_LAI[vl])[0] * 10
            except Exception:
                pass
        ve2 = np.isfinite(xe2)
        if ve2.sum() >= 15:
            try:
                et_slope_map[j, i] = theilslopes(xe2[ve2], YEARS_LAI[ve2])[0] * 10
            except Exception:
                pass
            xve2 = xe2[ve2]; n3 = ve2.sum()
            s3 = 0
            for ii in range(n3 - 1):
                for jj in range(ii + 1, n3):
                    s3 += np.sign(xve2[jj] - xve2[ii])
            vs3 = n3 * (n3 - 1) * (2 * n3 + 5) / 18
            z3  = (s3 - 1) / np.sqrt(vs3) if s3 > 0 else ((s3 + 1) / np.sqrt(vs3) if s3 < 0 else 0.0)
            et_sig_map[j, i] = 2 * (1 - stats.norm.cdf(abs(z3)))

# ─────────────────────────────────────────────────────────────────────────────
# 4. SPRING ET -> JA CHI CORRELATION
# ─────────────────────────────────────────────────────────────────────────────
print("[4/6] Spring LAI/ET -> JA CHI correlation ...")

df_chi = pd.read_csv(CHI_CSV)
print("  CSV columns:", list(df_chi.columns))

col_map = {"Mongolia": None, "S.China": None, "Korea-Japan": None}
for col in df_chi.columns:
    cl = col.lower().replace(' ', '').replace('-', '').replace('_', '')
    if 'mong' in cl:
        col_map["Mongolia"]    = col
    elif 'china' in cl or 'sc' in cl:
        col_map["S.China"]     = col
    elif 'korea' in cl or 'japan' in cl or 'kj' in cl:
        col_map["Korea-Japan"] = col

print("  col_map:", col_map)

reg_spring_corr = {}
for rname, (lat_s, lat_n, lon_w, lon_e) in REGIONS.items():
    lai_ts = area_wt_mean(lai_total, lats_lai, lons_lai, (lat_s, lat_n), (lon_w, lon_e), land_lai)
    et_ts  = area_wt_mean(et_mam,   lats_lai, lons_lai, (lat_s, lat_n), (lon_w, lon_e), land_lai)

    col = col_map.get(rname)
    if col and col in df_chi.columns:
        chi_ts = df_chi[df_chi['year'].isin(YEARS_LAI)].set_index('year')[col].reindex(YEARS_LAI).values.astype(float)
    else:
        print(f"  WARNING: no CHI column for {rname}")
        chi_ts = np.full(NY_LAI, np.nan)

    valid = np.isfinite(lai_ts) & np.isfinite(chi_ts)
    r_lai, p_lai, r_et, p_et = np.nan, np.nan, np.nan, np.nan
    if valid.sum() > 10:
        r_lai, p_lai = stats.pearsonr(lai_ts[valid], chi_ts[valid])
        r_et,  p_et  = stats.pearsonr(et_ts [valid], chi_ts[valid])

    reg_spring_corr[rname] = dict(lai_ts=lai_ts, et_ts=et_ts, chi_ts=chi_ts,
                                   r_lai=r_lai, p_lai=p_lai, r_et=r_et, p_et=p_et)
    print(f"  {rname}: r(LAI,CHI)={r_lai:.2f} p={p_lai:.3f}  r(ET,CHI)={r_et:.2f} p={p_et:.3f}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. 2022 CASE STUDY ANOMALY MAPS
# ─────────────────────────────────────────────────────────────────────────────
print("[5/6] 2022 anomaly maps ...")

# VPD / Tair: use years_ja (from HFD times)
BASE_YRS = (years_ja >= 1982) & (years_ja <= 2011)
YR_2022  = (years_ja == 2022)

tair_clim     = np.nanmean(tair_ja[BASE_YRS], axis=0)
tair_2022     = np.nanmean(tair_ja[YR_2022],  axis=0)
tair_anom_2022= tair_2022 - tair_clim

vpd_clim      = np.nanmean(vpd_ja[BASE_YRS], axis=0)
vpd_std       = np.nanstd (vpd_ja[BASE_YRS], axis=0)
vpd_2022      = np.nanmean(vpd_ja[YR_2022],  axis=0)
vpd_anom_2022 = (vpd_2022 - vpd_clim) / (vpd_std + 1e-9)

# SM: use years_sm_ja (independent from SM file times)
BASE_SM  = (years_sm_ja >= 1982) & (years_sm_ja <= 2011)
YR_SM_22 = (years_sm_ja == 2022)
sm_clim_mean  = np.nanmean(sm_ja[BASE_SM],  axis=0)
sm_clim_std   = np.nanstd (sm_ja[BASE_SM],  axis=0)
sm_anom_2022  = (np.nanmean(sm_ja[YR_SM_22], axis=0) - sm_clim_mean) / (sm_clim_std + 1e-9)

# ─────────────────────────────────────────────────────────────────────────────
# 6. FIGURE
# ─────────────────────────────────────────────────────────────────────────────
print("[6/6] Plotting ...")

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
})

proj   = ccrs.PlateCarree()
EXTENT = [LON_MIN, LON_MAX, LAT_MIN, LAT_MAX]
fig    = plt.figure(figsize=(17, 11))

map_specs = [
    (vpd_slope_map,  lats_v_ea,  lons_v_ea,  'RdBu_r', 0.20, 'VPD trend (JA, actual)',         'hPa decade$^{-1}$',                  vpd_sig_map, 'a'),
    (vpd_T_map,      lats_v_ea,  lons_v_ea,  'RdBu_r', 0.20, 'VPD trend: T-driven (CC)',        'hPa decade$^{-1}$',                  None,        'b'),
    (vpd_RH_map,     lats_v_ea,  lons_v_ea,  'RdBu_r', 0.10, 'VPD trend: humidity change',      'hPa decade$^{-1}$',                  None,        'c'),
    (lai_slope_map,  lats_lai,   lons_lai,   'RdYlGn', 0.10, 'Spring LAI trend (MAM)',           'm$^2$ m$^{-2}$ decade$^{-1}$',       None,        'd'),
    (et_slope_map,   lats_lai,   lons_lai,   'RdBu_r', 5.0,  'Spring ET trend (MAM, SLHF-based)','mm month$^{-1}$ decade$^{-1}$',      et_sig_map,  'e'),
]

for idx, (data, lats_, lons_, cmap, vmax, title, cblabel, sig, letter) in enumerate(map_specs):
    ax = fig.add_subplot(2, 3, idx + 1, projection=proj)
    ax.set_extent(EXTENT, crs=proj)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4)
    ax.add_feature(cfeature.BORDERS,   linewidth=0.3, linestyle=':')
    ax.add_feature(cfeature.LAND, facecolor='#f5f5f5', zorder=0)
    lon2d, lat2d = np.meshgrid(lons_, lats_)
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    pc   = ax.pcolormesh(lon2d, lat2d, data, cmap=cmap, norm=norm,
                         transform=proj, rasterized=True)
    if sig is not None:
        ax.contourf(lon2d, lat2d,
                    ((sig < 0.05) & np.isfinite(data)).astype(float),
                    levels=[0.5, 1.5], colors='none', hatches=['///'],
                    transform=proj)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4,
                      xlocs=range(70, 160, 20), ylocs=range(20, 70, 10))
    gl.top_labels = False; gl.right_labels = False
    ax.set_title(f"({letter}) {title}", loc='left', fontweight='bold', fontsize=9)
    cb = plt.colorbar(pc, ax=ax, orientation='horizontal', pad=0.03, fraction=0.04, aspect=30)
    cb.set_label(cblabel, fontsize=8); cb.ax.tick_params(labelsize=7)

# Panel (f): 2022 T2m anomaly + VPD + SM contours
ax6 = fig.add_subplot(2, 3, 6, projection=proj)
ax6.set_extent(EXTENT, crs=proj)
ax6.add_feature(cfeature.COASTLINE, linewidth=0.4)
ax6.add_feature(cfeature.BORDERS,   linewidth=0.3, linestyle=':')
ax6.add_feature(cfeature.LAND, facecolor='#f5f5f5', zorder=0)
lon2d_v, lat2d_v = np.meshgrid(lons_v_ea, lats_v_ea)
lon2d_e, lat2d_e = np.meshgrid(lons_ea,   lats_ea)
norm6 = mcolors.TwoSlopeNorm(vmin=-4, vcenter=0, vmax=4)
pc6   = ax6.pcolormesh(lon2d_v, lat2d_v, tair_anom_2022, cmap='RdBu_r',
                       norm=norm6, transform=proj, rasterized=True)
ax6.contour(lon2d_v, lat2d_v, vpd_anom_2022,  levels=[1.0],
            colors='darkorange', linewidths=1.2, transform=proj)
ax6.contour(lon2d_e, lat2d_e, sm_anom_2022,   levels=[-1.0],
            colors='royalblue', linewidths=1.0, linestyles='--', transform=proj)
leg_h = [
    Line2D([0], [0], color='darkorange', linewidth=1.5, label='VPD > +1\u03c3'),
    Line2D([0], [0], color='royalblue',  linewidth=1.2, linestyle='--', label='SM < \u22121\u03c3'),
]
ax6.legend(handles=leg_h, loc='lower left', fontsize=7, framealpha=0.9)
gl6 = ax6.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4,
                    xlocs=range(70, 160, 20), ylocs=range(20, 70, 10))
gl6.top_labels = False; gl6.right_labels = False
ax6.set_title('(f) JA 2022 T2m anomaly + VPD/SM contours',
              loc='left', fontweight='bold', fontsize=9)
cb6 = plt.colorbar(pc6, ax=ax6, orientation='horizontal', pad=0.03, fraction=0.04, aspect=30)
cb6.set_label('T2m anomaly (\u00b0C)', fontsize=8); cb6.ax.tick_params(labelsize=7)

# Inset text with VPD decomp numbers
if reg_decomp:
    lines = ["VPD trend decomp. (hPa dec\u207b\u00b9):"]
    for rn, rv in reg_decomp.items():
        frac = rv['vpd_T'] / rv['vpd_slope'] * 100 if rv['vpd_slope'] != 0 else np.nan
        lines.append(f"  {rn[:8]}: obs={rv['vpd_slope']:.3f}  CC={rv['vpd_T']:.3f} ({frac:.0f}%)  \u0394RH={rv['vpd_RH']:.3f}")
    fig.axes[0].text(0.02, 0.05, '\n'.join(lines), transform=fig.axes[0].transAxes,
                     fontsize=6.5, va='bottom', ha='left',
                     bbox=dict(facecolor='white', alpha=0.88, edgecolor='#999', pad=2))

plt.suptitle("CHI Supplementary: VPD Decomposition | Spring LAI/ET | 2022 Case Study",
             fontsize=11, fontweight='bold', y=1.01)
plt.tight_layout(rect=[0, 0, 1, 1])
plt.savefig(OUT_FIG, dpi=200, bbox_inches='tight')
plt.savefig(OUT_PDF, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {OUT_FIG}")

# ── Spring ET -> CHI detrended scatter ───────────────────────────────────────
fig2, axes2 = plt.subplots(1, 3, figsize=(12, 4.5))
for ax2, rname in zip(axes2, REGIONS):
    d      = reg_spring_corr[rname]
    color  = REG_COLORS[rname]
    valid  = np.isfinite(d['et_ts']) & np.isfinite(d['chi_ts'])
    if valid.sum() < 5:
        ax2.set_title(f"{rname} (insufficient data)"); continue
    yrs_v    = YEARS_LAI[valid]
    et_v     = d['et_ts'][valid]
    chi_v    = d['chi_ts'][valid]
    et_anom  = et_v  - np.polyval(np.polyfit(yrs_v, et_v,  1), yrs_v)
    chi_anom = chi_v - np.polyval(np.polyfit(yrs_v, chi_v, 1), yrs_v)
    r, p     = stats.pearsonr(et_anom, chi_anom)
    ax2.scatter(et_anom, chi_anom, c=color, s=25, alpha=0.65)
    mk22 = yrs_v == 2022
    if mk22.any():
        ax2.scatter(et_anom[mk22], chi_anom[mk22], c='k', s=100,
                    zorder=5, marker='*', label='2022')
    m, b = np.polyfit(et_anom, chi_anom, 1)
    xx   = np.linspace(et_anom.min(), et_anom.max(), 50)
    ax2.plot(xx, m * xx + b, '--', color=color, linewidth=1.5)
    sig_str = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'
    ax2.set_title(f"{rname}\nr = {r:.2f} {sig_str}", fontsize=9, fontweight='bold')
    ax2.set_xlabel('Spring ET anomaly\n(mm month$^{-1}$, detrended)', fontsize=8)
    ax2.set_ylabel('JA CHI anomaly ($\\sigma$, detrended)', fontsize=8)
    ax2.axhline(0, color='k', linewidth=0.5)
    ax2.axvline(0, color='k', linewidth=0.5)
    if mk22.any():
        ax2.legend(fontsize=7)

plt.suptitle("MAM Spring ET $\\rightarrow$ JA CHI Intensity: Detrended Correlation by Region",
             fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig(SCATTER_FIG, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {SCATTER_FIG}")
print("\nAll analyses complete.")
