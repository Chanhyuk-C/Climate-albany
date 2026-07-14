#!/usr/bin/env python3
"""Category B vs SCAND: confirm that detached high = SCAND-driven pathway.
1. Compute daily SCAND index (Eurasia Z500 EOF2)
2. Compare SCAND distribution for A vs B
3. Partial correlation: EOF2 ~ VON + SCAND
4. Decompose EOF2 into two pathways
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np, pandas as pd, xarray as xr
from scipy import stats, signal
from scipy.ndimage import gaussian_filter
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import apply_style, CMAP_DIV, PROJ, despine

apply_style()
G = 9.80665
Y0, Y1 = 1982, 2023
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
ZF = BASE + "/004.Teleconnection/data/ERA5-z500_pentad_19802025.nc"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)
SAH_TH, WNP_TH = 12520, 5880


def roll(da, lon_range, lat_range):
    return (da.assign_coords(longitude=((da.longitude + 180) % 360) - 180)
            .sortby("longitude")
            .sel(longitude=slice(lon_range[0], lon_range[1]),
                 latitude=slice(lat_range[1], lat_range[0]))
            .sortby("latitude"))


def von_edge(z2, z5, latv, lonv):
    lm = (lonv >= 115) & (lonv <= 145)
    rows = ((z2[:, lm] >= SAH_TH) & (z5[:, lm] >= WNP_TH)).any(axis=1)
    idx = np.where(rows)[0]
    return np.nan if len(idx) == 0 else float(latv[idx[-1]])


# === 1. EOF2 pattern (East Asia, 90-150E, 15-60N) ===
print("1. EA EOF2 pattern...", flush=True)
ds = xr.open_dataset(ZF)
z = (ds.z.sel(time=slice(str(Y0), str(Y1)),
              lat=slice(15, 60), lon=slice(90, 150)) / G).load()
ds.close()
tt = pd.to_datetime(z.time.values)
ja = (tt.month >= 7) & (tt.month <= 8)
ann = z.isel(time=ja).groupby("time.year").mean("time")
x = signal.detrend(ann.values - ann.values.mean(0), axis=0)
nt, ny, nx = x.shape
w = np.sqrt(np.cos(np.deg2rad(ann.lat.values)))[:, None]
flat = x.reshape(nt, -1)
wflat = np.broadcast_to(w, (ny, nx)).ravel()
Cov = (flat * wflat) @ (flat * wflat).T
ev, U = np.linalg.eigh(Cov)
ii = np.argsort(ev)[::-1]
pc = U[:, ii[1]] * np.sqrt(ev[ii[1]])
pc = (pc - pc.mean()) / pc.std(ddof=1)
pat_ea = (pc @ flat / (pc @ pc)).reshape(ny, nx)
la_ea, lo_ea = ann.lat.values, ann.lon.values
if np.nanmean(pat_ea[np.ix_((la_ea >= 30) & (la_ea <= 42),
                              (lo_ea >= 120) & (lo_ea <= 145))]) < 0:
    pat_ea = -pat_ea

# === 2. SCAND pattern (Eurasia Z500 EOF2, 0-180E, 20-90N, raw) ===
print("2. SCAND pattern (Eurasia EOF2)...", flush=True)
ds = xr.open_dataset(ZF)
z_eu = (ds.z.sel(time=slice(str(Y0), str(Y1)),
                 lat=slice(20, 90), lon=slice(0, 180)) / G).load()
ds.close()
tt_eu = pd.to_datetime(z_eu.time.values)
ja_eu = (tt_eu.month >= 7) & (tt_eu.month <= 8)
ann_eu = z_eu.isel(time=ja_eu).groupby("time.year").mean("time")
# Raw (no detrend) as per analysis_summary
x_eu = ann_eu.values.astype(np.float64) - ann_eu.values.astype(np.float64).mean(0)
nt_eu, ny_eu, nx_eu = x_eu.shape
w_eu = np.sqrt(np.maximum(np.cos(np.deg2rad(ann_eu.lat.values)), 0))[:, None]
flat_eu = x_eu.reshape(nt_eu, -1)
wflat_eu = np.broadcast_to(w_eu, (ny_eu, nx_eu)).ravel()
Cov_eu = (flat_eu * wflat_eu) @ (flat_eu * wflat_eu).T
ev_eu, U_eu = np.linalg.eigh(Cov_eu)
ii_eu = np.argsort(ev_eu)[::-1]
# EOF2 = SCAND
pc_scand = U_eu[:, ii_eu[1]] * np.sqrt(ev_eu[ii_eu[1]])
pc_scand = (pc_scand - pc_scand.mean()) / pc_scand.std(ddof=1)
pat_scand = (pc_scand @ flat_eu / (pc_scand @ pc_scand)).reshape(ny_eu, nx_eu)
la_eu, lo_eu = ann_eu.lat.values, ann_eu.lon.values

# Sign convention: Scandinavian region (55-70N, 10-40E) positive
if np.nanmean(pat_scand[np.ix_((la_eu >= 55) & (la_eu <= 70),
                                 (lo_eu >= 10) & (lo_eu <= 40))]) < 0:
    pat_scand = -pat_scand
    pc_scand = -pc_scand
print(f"   SCAND variance: {100*ev_eu[ii_eu[1]]/ev_eu[ii_eu[:10]].sum():.1f}%")

# === 3. Daily computation: EOF2, SCAND, VON for all JA days ===
print("3. Loading daily data...", flush=True)

# Build DOY climatology for EOF and SCAND domains
doy_z5_ea = {}   # EOF domain
doy_z5_eu = {}   # SCAND domain

for y in years:
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    z5_ea = roll(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
                 (90, 150), (15, 60)).load()
    z5_eu = roll(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
                 (0, 180), (20, 90)).load()
    d.close()
    for k, dt in enumerate(pd.to_datetime(z5_ea.time.values)):
        key = dt.strftime("%m-%d")
        if key not in doy_z5_ea:
            doy_z5_ea[key] = []
        doy_z5_ea[key].append(z5_ea.isel(time=k).values)
        if key not in doy_z5_eu:
            doy_z5_eu[key] = []
        doy_z5_eu[key].append(z5_eu.isel(time=k).values)

# Climatology + trend
def build_clim_trend(doy_dict):
    clim = {k: np.mean(v, axis=0) for k, v in doy_dict.items()}
    trend = {}
    for key, vals in doy_dict.items():
        arr = np.array(vals)
        yrs_arr = np.array(years[:len(arr)], dtype=float)
        ym = yrs_arr.mean()
        y0 = yrs_arr - ym
        slope = np.tensordot(y0, arr - arr.mean(0), axes=(0, 0)) / np.sum(y0**2)
        trend[key] = (arr.mean(0), slope, ym)
    return clim, trend

clim_ea, trend_ea = build_clim_trend(doy_z5_ea)
clim_eu, trend_eu = build_clim_trend(doy_z5_eu)

# Now compute daily indices
print("4. Computing daily indices...", flush=True)
all_eof2 = []
all_scand = []
all_von = []
all_years_arr = []

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    z5_ea = roll(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
                 (90, 150), (15, 60)).load()
    z5_eu = roll(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
                 (0, 180), (20, 90)).load()
    # For VON: wider domain + Z200
    z5_bnd = roll(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
                  (90, 160), (15, 60)).load()
    z2_bnd = roll(d.z.sel(level=200, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
                  (90, 160), (15, 60)).load()
    d.close()

    latv_b = z5_bnd.latitude.values
    lonv_b = z5_bnd.longitude.values
    dates_y = pd.to_datetime(z5_ea.time.values)

    for k, dt in enumerate(dates_y):
        key = dt.strftime("%m-%d")

        # EOF2 projection
        field_ea = z5_ea.isel(time=k).values
        if key in trend_ea:
            c, s, ym = trend_ea[key]
            expected_ea = c + s * (y - ym)
        else:
            expected_ea = clim_ea[key]
        anom_ea = field_ea - expected_ea
        proj_eof2 = np.nansum(anom_ea * pat_ea) / np.nansum(pat_ea**2)

        # SCAND projection (raw anomaly, no detrend, matching pentad definition)
        field_eu = z5_eu.isel(time=k).values
        anom_eu = field_eu - clim_eu[key]  # raw anomaly (no detrend)
        proj_scand = np.nansum(anom_eu * pat_scand) / np.nansum(pat_scand**2)

        # VON
        z5v = z5_bnd.isel(time=k).values
        z2v = z2_bnd.isel(time=k).values
        von = von_edge(z2v, z5v, latv_b, lonv_b)

        all_eof2.append(proj_eof2)
        all_scand.append(proj_scand)
        all_von.append(von)
        all_years_arr.append(y)

print("   Done.                    ")

all_eof2 = np.array(all_eof2)
all_scand = np.array(all_scand)
all_von = np.array(all_von)

# Standardize
eof2_z = (all_eof2 - all_eof2.mean()) / all_eof2.std(ddof=1)
scand_z = (all_scand - all_scand.mean()) / all_scand.std(ddof=1)

# === 4. Categories ===
valid = np.isfinite(all_von) & np.isfinite(eof2_z) & np.isfinite(scand_z)
von_median = np.nanmedian(all_von[valid])
thresh_eof2 = 0.5

cond_A = valid & (eof2_z >= thresh_eof2) & (all_von >= von_median)
cond_B = valid & (eof2_z >= thresh_eof2) & (all_von < von_median)
cond_C = valid & (eof2_z < -thresh_eof2) & (all_von >= von_median)
cond_D = valid & (eof2_z < -thresh_eof2) & (all_von < von_median)

print(f"\n=== Category SCAND statistics ===")
print(f"A (extension): SCAND = {scand_z[cond_A].mean():+.2f} ± {scand_z[cond_A].std():.2f} SD")
print(f"B (detached):  SCAND = {scand_z[cond_B].mean():+.2f} ± {scand_z[cond_B].std():.2f} SD")
print(f"C (EOF2-/VON+): SCAND = {scand_z[cond_C].mean():+.2f} ± {scand_z[cond_C].std():.2f} SD")
print(f"D (EOF2-/VON-): SCAND = {scand_z[cond_D].mean():+.2f} ± {scand_z[cond_D].std():.2f} SD")

# T-test: B vs A SCAND
t_BA, p_BA = stats.ttest_ind(scand_z[cond_B], scand_z[cond_A])
print(f"B vs A SCAND: t={t_BA:.2f}, p={p_BA:.1e}")

# === 5. Correlations and partial correlations ===
print(f"\n=== Correlations (daily, JA) ===")
v = valid
r_eof2_von, p1 = stats.pearsonr(eof2_z[v], all_von[v])
r_eof2_scand, p2 = stats.pearsonr(eof2_z[v], scand_z[v])
r_von_scand, p3 = stats.pearsonr(all_von[v], scand_z[v])
print(f"r(EOF2, VON)   = {r_eof2_von:.3f}  (p={p1:.1e})")
print(f"r(EOF2, SCAND) = {r_eof2_scand:.3f}  (p={p2:.1e})")
print(f"r(VON, SCAND)  = {r_von_scand:.3f}  (p={p3:.1e})")

# Partial correlations
def partial_r(x, y, z):
    """Partial correlation r(x,y|z)."""
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    return stats.pearsonr(rx, ry)

pr_eof2_von_scand = partial_r(eof2_z[v], all_von[v], scand_z[v])
pr_eof2_scand_von = partial_r(eof2_z[v], scand_z[v], all_von[v])
print(f"\nPartial r(EOF2, VON | SCAND)   = {pr_eof2_von_scand[0]:.3f}  (p={pr_eof2_von_scand[1]:.1e})")
print(f"Partial r(EOF2, SCAND | VON)   = {pr_eof2_scand_von[0]:.3f}  (p={pr_eof2_scand_von[1]:.1e})")

# Multiple regression: EOF2 = a*VON + b*SCAND + c
from numpy.linalg import lstsq
X = np.column_stack([all_von[v], scand_z[v], np.ones(v.sum())])
beta, _, _, _ = lstsq(X, eof2_z[v], rcond=None)
yhat = X @ beta
r2 = 1 - np.sum((eof2_z[v] - yhat)**2) / np.sum((eof2_z[v] - eof2_z[v].mean())**2)
# Semi-partial R²
yhat_von_only = np.column_stack([all_von[v], np.ones(v.sum())]) @ \
    lstsq(np.column_stack([all_von[v], np.ones(v.sum())]), eof2_z[v], rcond=None)[0]
yhat_scand_only = np.column_stack([scand_z[v], np.ones(v.sum())]) @ \
    lstsq(np.column_stack([scand_z[v], np.ones(v.sum())]), eof2_z[v], rcond=None)[0]
r2_von = 1 - np.sum((eof2_z[v] - yhat_von_only)**2) / np.sum((eof2_z[v] - eof2_z[v].mean())**2)
r2_scand = 1 - np.sum((eof2_z[v] - yhat_scand_only)**2) / np.sum((eof2_z[v] - eof2_z[v].mean())**2)
sr2_von = r2 - r2_scand  # semi-partial R² for VON
sr2_scand = r2 - r2_von  # semi-partial R² for SCAND
print(f"\nMultiple regression: EOF2 = {beta[0]:.4f}*VON + {beta[1]:.3f}*SCAND + {beta[2]:.3f}")
print(f"R² = {r2:.3f}")
print(f"Semi-partial R²: VON = {sr2_von:.3f} ({100*sr2_von:.1f}%), SCAND = {sr2_scand:.3f} ({100*sr2_scand:.1f}%)")

# === 6. PLOT ===
print("\n6. Plotting...", flush=True)
fig = plt.figure(figsize=(18, 14))
gs = fig.add_gridspec(3, 4, left=0.06, right=0.96, top=0.92, bottom=0.05,
                       hspace=0.35, wspace=0.30)

# (a) SCAND pattern
ax = fig.add_subplot(gs[0, 0], projection=PROJ)
ax.set_extent([-10, 175, 20, 80], crs=PROJ)
ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED")
ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
ax.coastlines("50m", lw=0.55)
lev = np.linspace(-25, 25, 21)
cf = ax.contourf(lo_eu, la_eu, pat_scand, levels=lev, cmap=CMAP_DIV,
                 extend="both", transform=PROJ)
ax.set_title("(a) SCAND pattern\n(Eurasia Z500 EOF2)", loc="left",
             fontweight="bold", fontsize=10)
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.08, shrink=0.85, aspect=25,
             label="gpm per 1 SD")

# (b) EA EOF2 pattern
ax = fig.add_subplot(gs[0, 1], projection=PROJ)
ax.set_extent([85, 155, 15, 60], crs=PROJ)
ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED")
ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
ax.coastlines("50m", lw=0.55)
lev2 = np.linspace(-20, 20, 21)
cf = ax.contourf(lo_ea, la_ea, pat_ea, levels=lev2, cmap=CMAP_DIV,
                 extend="both", transform=PROJ)
ax.set_title("(b) EA EOF2 pattern\n(90-150E, 15-60N)", loc="left",
             fontweight="bold", fontsize=10)
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.08, shrink=0.85, aspect=25,
             label="gpm per 1 SD")

# (c) SCAND distribution by category
ax = fig.add_subplot(gs[0, 2])
cats_data = [
    ("A: extension", scand_z[cond_A], "#B22222"),
    ("B: detached", scand_z[cond_B], "#E07A18"),
    ("C: EOF2-/VON+", scand_z[cond_C], "#2E7D32"),
    ("D: EOF2-/VON-", scand_z[cond_D], "#1565C0"),
]
positions = [1, 2, 3, 4]
bp = ax.boxplot([d for _, d, _ in cats_data], positions=positions, widths=0.6,
                patch_artist=True, showfliers=False)
for patch, (_, _, col) in zip(bp["boxes"], cats_data):
    patch.set_facecolor(col)
    patch.set_alpha(0.4)
for median in bp["medians"]:
    median.set_color("black")
    median.set_linewidth(2)
ax.set_xticks(positions)
ax.set_xticklabels(["A\nextension", "B\ndetached", "C\nEOF2-\nVON+", "D\nEOF2-\nVON-"],
                    fontsize=9)
ax.set_ylabel("SCAND index (SD)")
ax.set_title(f"(c) SCAND by category\nB vs A: t={t_BA:.1f}, p={p_BA:.1e}",
             loc="left", fontweight="bold", fontsize=10)
ax.axhline(0, color="#999", ls="--", lw=0.8)
despine(ax)

# (d) 3D scatter: EOF2 vs VON vs SCAND (2D projection with SCAND as color)
ax = fig.add_subplot(gs[0, 3])
sc = ax.scatter(all_von[v], eof2_z[v], c=scand_z[v], cmap="RdYlBu_r",
                s=4, alpha=0.4, vmin=-2.5, vmax=2.5, edgecolors="none", rasterized=True)
ax.axhline(thresh_eof2, color="#999", ls=":", lw=0.8)
ax.axhline(-thresh_eof2, color="#999", ls=":", lw=0.8)
ax.axvline(von_median, color="#999", ls=":", lw=0.8)
ax.set_xlabel("VON north (deg N)")
ax.set_ylabel("EOF2 projection (SD)")
ax.set_title("(d) EOF2 vs VON\n(colored by SCAND)", loc="left",
             fontweight="bold", fontsize=10)
cb = fig.colorbar(sc, ax=ax, orientation="vertical", pad=0.02, shrink=0.75)
cb.set_label("SCAND (SD)")
# Annotate quadrants
ax.text(0.85, 0.92, "A", transform=ax.transAxes, fontsize=12, fontweight="bold",
        color="#B22222", ha="center")
ax.text(0.15, 0.92, "B", transform=ax.transAxes, fontsize=12, fontweight="bold",
        color="#E07A18", ha="center")
despine(ax)

# --- Row 2: Pathway decomposition ---
# (e) EOF2 vs SCAND scatter
ax = fig.add_subplot(gs[1, 0])
ax.scatter(scand_z[v], eof2_z[v], c=all_von[v], cmap="YlOrRd", s=5, alpha=0.4,
           vmin=25, vmax=45, edgecolors="none", rasterized=True)
r_es = stats.pearsonr(scand_z[v], eof2_z[v])
ax.text(0.05, 0.95, f"r={r_es[0]:.3f}\np={r_es[1]:.1e}", transform=ax.transAxes,
        va="top", fontsize=10, fontweight="bold")
ax.set_xlabel("SCAND (SD)")
ax.set_ylabel("EOF2 (SD)")
ax.set_title("(e) SCAND vs EOF2\n(colored by VON)", loc="left",
             fontweight="bold", fontsize=10)
despine(ax)

# (f) EOF2 vs VON scatter
ax = fig.add_subplot(gs[1, 1])
sc = ax.scatter(all_von[v], eof2_z[v], c=scand_z[v], cmap="RdYlBu_r", s=5, alpha=0.4,
                vmin=-2.5, vmax=2.5, edgecolors="none", rasterized=True)
r_ev = stats.pearsonr(all_von[v], eof2_z[v])
ax.text(0.05, 0.95, f"r={r_ev[0]:.3f}\np={r_ev[1]:.1e}", transform=ax.transAxes,
        va="top", fontsize=10, fontweight="bold")
ax.set_xlabel("VON north (deg N)")
ax.set_ylabel("EOF2 (SD)")
ax.set_title("(f) VON vs EOF2\n(colored by SCAND)", loc="left",
             fontweight="bold", fontsize=10)
despine(ax)

# (g) Partial regression plots
ax = fig.add_subplot(gs[1, 2])
# Partial: EOF2 | SCAND vs VON | SCAND
res_eof2 = eof2_z[v] - np.polyval(np.polyfit(scand_z[v], eof2_z[v], 1), scand_z[v])
res_von = all_von[v] - np.polyval(np.polyfit(scand_z[v], all_von[v], 1), scand_z[v])
ax.scatter(res_von, res_eof2, s=3, alpha=0.3, c="#555", rasterized=True)
# Fit line
sl, ic, r, p, se = stats.linregress(res_von, res_eof2)
xfit = np.linspace(res_von.min(), res_von.max(), 100)
ax.plot(xfit, sl * xfit + ic, color="#B22222", lw=2)
ax.text(0.05, 0.95, f"partial r={pr_eof2_von_scand[0]:.3f}\np={pr_eof2_von_scand[1]:.1e}",
        transform=ax.transAxes, va="top", fontsize=10, fontweight="bold", color="#B22222")
ax.set_xlabel("VON residual (SCAND removed)")
ax.set_ylabel("EOF2 residual (SCAND removed)")
ax.set_title("(g) Partial: EOF2~VON | SCAND", loc="left",
             fontweight="bold", fontsize=10)
despine(ax)

ax = fig.add_subplot(gs[1, 3])
# Partial: EOF2 | VON vs SCAND | VON
res_eof2_v = eof2_z[v] - np.polyval(np.polyfit(all_von[v], eof2_z[v], 1), all_von[v])
res_scand_v = scand_z[v] - np.polyval(np.polyfit(all_von[v], scand_z[v], 1), all_von[v])
ax.scatter(res_scand_v, res_eof2_v, s=3, alpha=0.3, c="#555", rasterized=True)
sl2, ic2, r2_, p2_, se2 = stats.linregress(res_scand_v, res_eof2_v)
xfit2 = np.linspace(res_scand_v.min(), res_scand_v.max(), 100)
ax.plot(xfit2, sl2 * xfit2 + ic2, color="#E07A18", lw=2)
ax.text(0.05, 0.95, f"partial r={pr_eof2_scand_von[0]:.3f}\np={pr_eof2_scand_von[1]:.1e}",
        transform=ax.transAxes, va="top", fontsize=10, fontweight="bold", color="#E07A18")
ax.set_xlabel("SCAND residual (VON removed)")
ax.set_ylabel("EOF2 residual (VON removed)")
ax.set_title("(h) Partial: EOF2~SCAND | VON", loc="left",
             fontweight="bold", fontsize=10)
despine(ax)

# --- Row 3: Variance decomposition summary ---
# (i) Venn diagram style bar chart
ax = fig.add_subplot(gs[2, 0:2])
labels = ["VON\n(subtropical)", "SCAND\n(midlat wave)", "Shared", "Unexplained"]
r2_shared = r2_von + r2_scand - r2
values = [sr2_von, sr2_scand, r2_shared, 1 - r2]
colors = ["#B22222", "#E07A18", "#9E9E9E", "#E0E0E0"]
bars = ax.barh(labels[::-1], [v * 100 for v in values[::-1]], color=colors[::-1],
               edgecolor="#333", linewidth=0.8)
for bar, val in zip(bars, values[::-1]):
    ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
            f"{val*100:.1f}%", va="center", fontsize=11, fontweight="bold")
ax.set_xlabel("Variance explained (%)")
ax.set_title(f"(i) EOF2 variance decomposition (R²={r2:.3f})",
             loc="left", fontweight="bold", fontsize=11)
ax.set_xlim(0, 85)
despine(ax)

# (j) Pathway diagram (text)
ax = fig.add_subplot(gs[2, 2:])
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")

# Pathway 1: VON → EOF2
ax.annotate("", xy=(5.5, 7.5), xytext=(1.5, 7.5),
            arrowprops=dict(arrowstyle="-|>", color="#B22222", lw=3))
ax.text(0.5, 7.5, "VON\n(SAH-WNPSH\nnorthward)", fontsize=12, fontweight="bold",
        va="center", ha="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFCDD2", edgecolor="#B22222", lw=2))
ax.text(3.5, 7.9, f"partial r = {pr_eof2_von_scand[0]:.3f}***", fontsize=10,
        color="#B22222", fontweight="bold", ha="center")
ax.text(3.5, 7.2, f"SR² = {sr2_von*100:.1f}%", fontsize=10,
        color="#B22222", ha="center")

# Pathway 2: SCAND → EOF2
ax.annotate("", xy=(5.5, 4.5), xytext=(1.5, 4.5),
            arrowprops=dict(arrowstyle="-|>", color="#E07A18", lw=3))
ax.text(0.5, 4.5, "SCAND\n(midlat\nwave train)", fontsize=12, fontweight="bold",
        va="center", ha="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFE0B2", edgecolor="#E07A18", lw=2))
ax.text(3.5, 4.9, f"partial r = {pr_eof2_scand_von[0]:.3f}***", fontsize=10,
        color="#E07A18", fontweight="bold", ha="center")
ax.text(3.5, 4.2, f"SR² = {sr2_scand*100:.1f}%", fontsize=10,
        color="#E07A18", ha="center")

# EOF2 box
ax.text(7, 6, "EA EOF2\n(Korea ridge)", fontsize=14, fontweight="bold",
        va="center", ha="center",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#E3F2FD", edgecolor="#1565C0", lw=2.5))

# VON-SCAND independence
ax.annotate("", xy=(1.5, 5.5), xytext=(1.5, 6.5),
            arrowprops=dict(arrowstyle="-", color="#999", lw=1.5, ls="--"))
ax.text(2.8, 6, f"r(VON,SCAND) = {r_von_scand:.3f}", fontsize=9,
        color="#666", ha="center", style="italic")

# → HFD
ax.annotate("", xy=(9.5, 6), xytext=(8.5, 6),
            arrowprops=dict(arrowstyle="-|>", color="#333", lw=2.5))
ax.text(9.7, 6, "Korea\nHFD", fontsize=12, fontweight="bold", va="center",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#C8E6C9", edgecolor="#2E7D32", lw=2))

ax.set_title("(j) Two independent pathways to EA EOF2", loc="left",
             fontweight="bold", fontsize=12)

fig.suptitle("EOF2 = VON (subtropical) + SCAND (midlatitude wave train): two independent pathways",
             fontsize=15, fontweight="bold")

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/analysis_catB_SCAND_comparison.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
print(f"\nSaved to {OUT}/analysis_catB_SCAND_comparison.{{png,pdf}}")
