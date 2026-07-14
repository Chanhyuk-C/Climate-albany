#!/usr/bin/env python3
"""Pathway-1 (Korea-Japan upper-level anticyclone) physical origin via
Takaya-Nakamura stationary Wave Activity Flux (WAF).

Regress JA Z200 (and Z850) onto the standardized KJ Z200 index, convert the
regressed geopotential anomaly to a QG streamfunction perturbation, and compute
the stationary WAF on the JA climatological 200-hPa basic state.  The WAF vectors
trace the Rossby wave train that feeds the KJ high -> lets us name the mechanism
(Silk-Road / circumglobal jet waveguide  vs  Pacific-Japan meridional train)."""
import os
os.environ["OMP_NUM_THREADS"] = "2"; os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np, pandas as pd, xarray as xr
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs, cartopy.feature as cfeature
from matplotlib.patches import Rectangle
import warnings; warnings.filterwarnings("ignore")

G = 9.80665; a_earth = 6.371e6; OMEGA = 7.292e-5
Y0, Y1 = 1982, 2023
YEARS = np.arange(Y0, Y1 + 1)
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
OUTD = ("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/"
        "004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/v2_seesaw/diagnostics")
KJ_LAT, KJ_LON = (35, 50), (120, 145)          # Z200_KJ index box (pathway 1)
DOM_LAT, DOM_LON = slice(80, 0), slice(0, 360)  # full longitude (rolled to -180..180 below)

# ---- WAF (Takaya-Nakamura 2001), copied verbatim from VON WAF script ----
def compute_waf(psi_anom, u_clim, v_clim, lats, lons, p_hPa):
    if lats[0] > lats[-1]:
        psi_anom = psi_anom[::-1]; u_clim = u_clim[::-1]; v_clim = v_clim[::-1]
        lats_asc = lats[::-1]; flipped = True
    else:
        lats_asc = lats; flipped = False
    ny, nx = psi_anom.shape
    lat_r = np.deg2rad(lats_asc); lon_r = np.deg2rad(lons)
    coslat = np.maximum(np.cos(lat_r)[:, None] * np.ones((ny, nx)), 0.1)
    dy = np.gradient(lat_r) * a_earth
    dx = np.gradient(lon_r) * a_earth * coslat
    dpsi_dx = np.gradient(psi_anom, axis=1) / dx
    dpsi_dy = np.gradient(psi_anom, axis=0) / dy[:, None]
    d2psi_dx2 = np.gradient(dpsi_dx, axis=1) / dx
    d2psi_dy2 = np.gradient(dpsi_dy, axis=0) / dy[:, None]
    d2psi_dxdy = np.gradient(dpsi_dx, axis=0) / dy[:, None]
    spd = np.sqrt(u_clim**2 + v_clim**2) + 1e-10
    p_coeff = (p_hPa / 1000.0) * coslat / (2.0 * spd)
    Fx = p_coeff * (u_clim * (dpsi_dx**2 - psi_anom * d2psi_dx2) +
                    v_clim * (dpsi_dx * dpsi_dy - psi_anom * d2psi_dxdy))
    Fy = p_coeff * (u_clim * (dpsi_dx * dpsi_dy - psi_anom * d2psi_dxdy) +
                    v_clim * (dpsi_dy**2 - psi_anom * d2psi_dy2))
    if flipped: Fx = Fx[::-1]; Fy = Fy[::-1]
    Fx = np.where(np.isfinite(Fx), Fx, 0); Fy = np.where(np.isfinite(Fy), Fy, 0)
    mag = np.sqrt(Fx**2 + Fy**2); vm = mag[mag > 0]
    if len(vm):
        cap = np.nanpercentile(vm, 99)
        Fx = np.where(mag > cap, Fx * cap / mag, Fx)
        Fy = np.where(mag > cap, Fy * cap / mag, Fy)
    return Fx, Fy

def z_to_psi(z_anom, lats):
    f = 2 * OMEGA * np.sin(np.deg2rad(lats))[:, None]
    f = np.where(np.abs(f) < 1e-6, np.sign(f) * 1e-6, f)
    return np.where(np.isfinite(G * z_anom / f), G * z_anom / f, 0)

def detrend_ax0(a):
    x = YEARS - YEARS.mean()
    b = np.polyfit(x, a.reshape(len(YEARS), -1), 1)
    fit = (np.outer(x, b[0]) + b[1]).reshape(a.shape)
    return a - fit

# ---- Load JA (Jul-Aug) mean fields ----
print("Loading JA Z200/U200/V200 (+Z850)...", flush=True)
z2, u2, v2, z8 = [], [], [], []
for y in YEARS:
    ds = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    sel = dict(latitude=DOM_LAT, longitude=DOM_LON,
               time=slice(f"{y}-07-01", f"{y}-08-31"))
    z2.append((ds["z"].sel(level=200, **sel).mean("time") / G).values)
    u2.append(ds["u"].sel(level=200, **sel).mean("time").values)
    v2.append(ds["v"].sel(level=200, **sel).mean("time").values)
    z8.append((ds["z"].sel(level=850, **sel).mean("time") / G).values)
    lats = ds["z"].sel(latitude=DOM_LAT).latitude.values
    lons = ds["z"].sel(longitude=DOM_LON).longitude.values
    ds.close()
    print(y, end=" ", flush=True)
print()
z2 = np.array(z2); u2 = np.array(u2); v2 = np.array(v2); z8 = np.array(z8)

# roll longitude 0..359 -> -180..180 so the Atlantic/upstream sector is visible
lons_r = np.where(lons > 180, lons - 360, lons)
order = np.argsort(lons_r)
lons = lons_r[order]
z2 = z2[:, :, order]; u2 = u2[:, :, order]; v2 = v2[:, :, order]; z8 = z8[:, :, order]

# ---- KJ index (JA Z200 cos-lat weighted over box), detrend + standardize ----
la = (lats >= KJ_LAT[0]) & (lats <= KJ_LAT[1])
lo = (lons >= KJ_LON[0]) & (lons <= KJ_LON[1])
w = np.cos(np.deg2rad(lats[la]))[:, None]
kj = (z2[:, la][:, :, lo] * w[None]).sum((1, 2)) / (w.sum() * lo.sum())
kj_dt = kj - np.polyval(np.polyfit(YEARS - YEARS.mean(), kj, 1), YEARS - YEARS.mean())
kj_std = (kj_dt - kj_dt.mean()) / kj_dt.std()

# ---- Regress detrended fields on standardized index ----
def regress(field):
    fd = detrend_ax0(field)
    reg = (fd * kj_std[:, None, None]).mean(0)            # m per 1 sigma
    r = reg * 0.0; n = len(YEARS)
    fstd = fd.std(0); fstd[fstd == 0] = np.nan
    rr = (fd * kj_std[:, None, None]).mean(0) / fstd
    t = rr * np.sqrt((n - 2) / (1 - rr**2))
    p = 2 * stats.t.sf(np.abs(t), n - 2)
    return reg, p
print(f"DBG z2 finite={np.isfinite(z2).mean():.3f} lats={lats[:2]}..{lats[-2:]} nlat={len(lats)} nlon={len(lons)}")
print(f"DBG kj finite={np.isfinite(kj).mean():.3f} kj_std finite={np.isfinite(kj_std).mean():.3f} la.sum={la.sum()} lo.sum={lo.sum()} w.sum={float(w.sum()):.3f}")
z2_reg, z2_p = regress(z2)
z8_reg, z8_p = regress(z8)
print(f"DBG z2_reg finite={np.isfinite(z2_reg).mean():.3f}")

# ---- WAF from regressed psi on JA climatological basic state ----
psi = z_to_psi(z2_reg, lats)
uc, vc = u2.mean(0), v2.mean(0)
Fx, Fy = compute_waf(psi, uc, vc, lats, lons, 200.0)

# ---- Diagnostics: Silk-Road (zonal, mid-lat jet) vs Pacific-Japan (meridional, tropical) ----
def sector(latr, lonr):
    la_ = (lats >= latr[0]) & (lats <= latr[1]); lo_ = (lons >= lonr[0]) & (lons <= lonr[1])
    fx = np.abs(Fx[la_][:, lo_]); fy = np.abs(Fy[la_][:, lo_])
    return float(np.nanmean(fx)), float(np.nanmean(fy))
# upstream-of-KJ midlatitude corridor (Eurasian jet 35-50N, 40-120E) vs tropical WNP (10-25N,120-150E)
mj_fx, mj_fy = sector((35, 50), (40, 120))
tp_fx, tp_fy = sector((10, 25), (120, 150))
frac = lambda a, b: (b / (a + b)) if (a + b) > 0 else float("nan")
print("\n=== WAF orientation diagnostics ===")
print(f"global max|F|={np.nanmax(np.sqrt(Fx**2+Fy**2)):.4f}  z2_reg max|.|={np.nanmax(np.abs(z2_reg)):.2f} m/sigma")
print(f"Midlat jet corridor 35-50N,40-120E : |Fx|={mj_fx:.4f} |Fy|={mj_fy:.4f}  Fy/Ftot={frac(mj_fx,mj_fy):.2f}")
print(f"Tropical WNP 10-25N,120-150E       : |Fx|={tp_fx:.4f} |Fy|={tp_fy:.4f}  Fy/Ftot={frac(tp_fx,tp_fy):.2f}")
# Silk-Road wave train check: alternating v200 anomaly centers along 40N
v2_reg, _ = regress(v2)
la40 = np.argmin(np.abs(lats - 40))
v40 = v2_reg[la40]
signchg = np.sum(np.abs(np.diff(np.sign(v40[(lons >= 0) & (lons <= 140)]))) > 0)
print(f"v200 sign-changes along 40N (0-140E): {signchg}  (Silk-Road wavetrain if >=4)")

# ---- Plot ----
fig = plt.figure(figsize=(13, 8))
proj = ccrs.PlateCarree()
LON2, LAT2 = np.meshgrid(lons, lats)

def basemap(ax, title):
    ax.set_extent([-110, 178, 5, 78], crs=proj)
    ax.coastlines(lw=0.5, color="0.4")
    ax.add_feature(cfeature.BORDERS, lw=0.2, edgecolor="0.7")
    gl = ax.gridlines(draw_labels=True, lw=0.3, color="0.85")
    gl.top_labels = gl.right_labels = False
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left")
    ax.add_patch(Rectangle((KJ_LON[0], KJ_LAT[0]), KJ_LON[1]-KJ_LON[0], KJ_LAT[1]-KJ_LAT[0],
                 fill=False, ec="lime", lw=2, zorder=8, transform=proj))

# (a) Z200 regression + WAF + JA jet
ax = fig.add_subplot(2, 1, 1, projection=proj)
lv = np.linspace(-30, 30, 13)
cf = ax.contourf(LON2, LAT2, z2_reg, levels=lv, cmap="RdBu_r", extend="both", transform=proj)
sig = z2_p < 0.05
ax.scatter(LON2[sig], LAT2[sig], s=0.6, c="k", alpha=0.35, transform=proj, zorder=5)
ax.contour(LON2, LAT2, uc, levels=[20, 30, 40], colors="green", linewidths=0.8, transform=proj)
st = 3
ax.quiver(LON2[::st, ::st], LAT2[::st, ::st], Fx[::st, ::st], Fy[::st, ::st],
          scale=8, width=0.0022, color="k", transform=proj, zorder=6)
basemap(ax, "(a) JA Z200 regression on KJ index (shading, m/σ) + TN-WAF (arrows) + JA jet U200 (green)")
plt.colorbar(cf, ax=ax, shrink=0.7, pad=0.02, label="Z200 (m per σ)")

# (b) Z850 regression (tropical/lower-level signature for PJ check)
ax2 = fig.add_subplot(2, 1, 2, projection=proj)
lv8 = np.linspace(-15, 15, 13)
cf2 = ax2.contourf(LON2, LAT2, z8_reg, levels=lv8, cmap="RdBu_r", extend="both", transform=proj)
sig8 = z8_p < 0.05
ax2.scatter(LON2[sig8], LAT2[sig8], s=0.6, c="k", alpha=0.35, transform=proj, zorder=5)
basemap(ax2, "(b) JA Z850 regression on KJ index (lower-level; tropical WNP dipole => Pacific-Japan)")
plt.colorbar(cf2, ax=ax2, shrink=0.7, pad=0.02, label="Z850 (m per σ)")

fig.suptitle(f"Pathway-1 (Korea-Japan Z200 high) wave-train origin  |  JA {Y0}-{Y1}",
             fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.97])
out = f"{OUTD}/diag_Pathway1_WAF_origin.png"
plt.savefig(out, dpi=180, bbox_inches="tight")
print("SAVED", out, flush=True)
