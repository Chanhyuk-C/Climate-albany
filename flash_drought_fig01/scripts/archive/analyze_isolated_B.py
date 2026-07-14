#!/usr/bin/env python3
"""Isolated B analysis: are the 35% truly independent wave train events?
Compare: A composite vs Isolated B (>5d from A) vs Adjacent B (≤2d from A)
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
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from matplotlib.lines import Line2D
from fig_style_refined import apply_style, CMAP_DIV, PROJ, despine

apply_style()
plt.rcParams.update({"font.size": 11})
G = 9.80665
Y0, Y1 = 1982, 2023
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
ZF = BASE + "/004.Teleconnection/data/ERA5-z500_pentad_19802025.nc"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)
SAH_TH, WNP_TH = 12520, 5880
a_earth = 6.371e6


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


def ttest_comp(data, cond):
    sub = data[cond]
    return sub.mean(0) / (sub.std(0, ddof=1) / np.sqrt(sub.shape[0]))


# === 1. EOF2 pattern ===
print("1. EOF2 pattern...", flush=True)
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

# === 2. Load daily data ===
print("2. Loading daily data...", flush=True)
doy_z5_ea = {}
for y in years:
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    z5e = roll(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
               (90, 150), (15, 60)).load()
    d.close()
    for k, dt in enumerate(pd.to_datetime(z5e.time.values)):
        key = dt.strftime("%m-%d")
        if key not in doy_z5_ea:
            doy_z5_ea[key] = []
        doy_z5_ea[key].append(z5e.isel(time=k).values)

trend_ea = {}
for key, vals in doy_z5_ea.items():
    arr = np.array(vals)
    yrs_arr = np.array(years[:len(arr)], dtype=float)
    ym = yrs_arr.mean()
    y0 = yrs_arr - ym
    slope = np.tensordot(y0, arr - arr.mean(0), axes=(0, 0)) / np.sum(y0**2)
    trend_ea[key] = (arr.mean(0), slope, ym)

doy_z5w = {}; doy_z2w = {}
all_z5w = []; all_z2w = []
all_eof2 = []; all_von = []
all_year_tag = []; all_doy_tag = []

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    z5w = roll(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
               (-60, 180), (10, 80)).load()
    z2w = roll(d.z.sel(level=200, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
               (-60, 180), (10, 80)).load()
    z5e = roll(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
               (90, 150), (15, 60)).load()
    z5bnd = roll(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
                 (90, 160), (15, 60)).load()
    z2bnd = roll(d.z.sel(level=200, time=slice(f"{y}-07-01", f"{y}-08-31")) / G,
                 (90, 160), (15, 60)).load()
    d.close()

    latv_b = z5bnd.latitude.values
    lonv_b = z5bnd.longitude.values
    dates_y = pd.to_datetime(z5w.time.values)

    for k, dt in enumerate(dates_y):
        key = dt.strftime("%m-%d")
        z5w_v = z5w.isel(time=k).values.astype(np.float64)
        z2w_v = z2w.isel(time=k).values.astype(np.float64)
        if key not in doy_z5w: doy_z5w[key] = []
        doy_z5w[key].append(z5w_v)
        if key not in doy_z2w: doy_z2w[key] = []
        doy_z2w[key].append(z2w_v)
        all_z5w.append(z5w_v)
        all_z2w.append(z2w_v)

        z5e_v = z5e.isel(time=k).values
        if key in trend_ea:
            c, s, ym = trend_ea[key]
            expected = c + s * (y - ym)
        else:
            expected = np.mean(doy_z5_ea[key], axis=0)
        proj = np.nansum((z5e_v - expected) * pat_ea) / np.nansum(pat_ea**2)
        all_eof2.append(proj)

        von = von_edge(z2bnd.isel(time=k).values, z5bnd.isel(time=k).values,
                       latv_b, lonv_b)
        all_von.append(von)
        all_year_tag.append(y)
        all_doy_tag.append(key)

print("   Done.                    ")

latw = z5w.latitude.values
lonw = z5w.longitude.values
ndays = len(all_eof2)

all_z5w = np.array(all_z5w)
all_z2w = np.array(all_z2w)
all_eof2 = np.array(all_eof2)
all_von = np.array(all_von)
all_year_tag = np.array(all_year_tag)

doy_z5w_clim = {k: np.mean(v, axis=0) for k, v in doy_z5w.items()}
doy_z2w_clim = {k: np.mean(v, axis=0) for k, v in doy_z2w.items()}

all_z5w_anom = np.zeros_like(all_z5w)
all_z2w_anom = np.zeros_like(all_z2w)
for i in range(ndays):
    all_z5w_anom[i] = all_z5w[i] - doy_z5w_clim[all_doy_tag[i]]
    all_z2w_anom[i] = all_z2w[i] - doy_z2w_clim[all_doy_tag[i]]

eof2_z = (all_eof2 - all_eof2.mean()) / all_eof2.std(ddof=1)

# === 3. Categories + isolation ===
valid = np.isfinite(all_von) & np.isfinite(eof2_z)
von_median = np.nanmedian(all_von[valid])
thresh_eof2 = 0.5

cond_A = valid & (eof2_z >= thresh_eof2) & (all_von >= von_median)
cond_B = valid & (eof2_z >= thresh_eof2) & (all_von < von_median)

# Temporal distance of each B day to nearest A day
b_indices = np.where(cond_B)[0]
a_indices = np.where(cond_A)[0]
b_to_a_dist = np.array([
    np.min(np.abs(a_indices[all_year_tag[a_indices] == all_year_tag[bi]] - bi))
    if np.any(all_year_tag[a_indices] == all_year_tag[bi]) else 999
    for bi in b_indices
])

isolated_mask = b_to_a_dist > 5
adjacent_mask = b_to_a_dist <= 2

cond_B_iso = np.zeros(ndays, dtype=bool)
cond_B_iso[b_indices[isolated_mask]] = True
cond_B_adj = np.zeros(ndays, dtype=bool)
cond_B_adj[b_indices[adjacent_mask]] = True

print(f"A: N={cond_A.sum()}")
print(f"B total: N={cond_B.sum()}")
print(f"B isolated (>5d): N={cond_B_iso.sum()}")
print(f"B adjacent (≤2d): N={cond_B_adj.sum()}")

# === 4. WAF computation ===
print("3. Computing WAF...", flush=True)
lat_rad = np.deg2rad(latw)
dlon = np.deg2rad(np.diff(lonw).mean())
dlat = np.deg2rad(np.diff(latw).mean())
f_cor = 2 * 7.292e-5 * np.sin(lat_rad)[:, None]
f_cor = np.where(np.abs(f_cor) < 1e-6, 1e-6, f_cor)
coslat = np.cos(lat_rad)[:, None]

z5_clim_abs = np.mean(all_z5w, axis=0)
dz_dy = np.gradient(z5_clim_abs * G, dlat * a_earth, axis=0)
dz_dx = np.gradient(z5_clim_abs * G, axis=1) / (a_earth * coslat * dlon)
u_clim = -dz_dy / f_cor
v_clim = dz_dx / f_cor
U_mag = np.sqrt(u_clim**2 + v_clim**2)
U_mag = np.where(U_mag < 1, 1, U_mag)

def compute_waf(z5_anom):
    p = 0.5
    psi = z5_anom * G / f_cor
    psi_x = np.gradient(psi, axis=1) / (a_earth * coslat * dlon)
    psi_y = np.gradient(psi, axis=0) / (a_earth * dlat)
    psi_xx = np.gradient(psi_x, axis=1) / (a_earth * coslat * dlon)
    psi_yy = np.gradient(psi_y, axis=0) / (a_earth * dlat)
    psi_xy = np.gradient(psi_x, axis=0) / (a_earth * dlat)
    Fx = (p / (2 * U_mag)) * (u_clim * (psi_x**2 - psi * psi_xx) +
                                v_clim * (psi_x * psi_y - psi * psi_xy))
    Fy = (p / (2 * U_mag)) * (u_clim * (psi_x * psi_y - psi * psi_xy) +
                                v_clim * (psi_y**2 - psi * psi_yy))
    return gaussian_filter(Fx, 3), gaussian_filter(Fy, 3)

# Composites
comp_A = all_z5w_anom[cond_A].mean(0)
comp_B_iso = all_z5w_anom[cond_B_iso].mean(0)
comp_B_adj = all_z5w_anom[cond_B_adj].mean(0)

comp_A_z2 = all_z2w_anom[cond_A].mean(0)
comp_Biso_z2 = all_z2w_anom[cond_B_iso].mean(0)
comp_Badj_z2 = all_z2w_anom[cond_B_adj].mean(0)

waf_Ax, waf_Ay = compute_waf(comp_A)
waf_Bix, waf_Biy = compute_waf(comp_B_iso)
waf_Bax, waf_Bay = compute_waf(comp_B_adj)

# === 5. Spatial pattern correlation between modes ===
print("4. Pattern correlations...", flush=True)
# Mask to relevant region (20-70N, -40-170E)
lat_m = (latw >= 20) & (latw <= 70)
lon_m = (lonw >= -40) & (lonw <= 170)
m = np.ix_(lat_m, lon_m)

r_Biso_A = stats.pearsonr(comp_B_iso[m].ravel(), comp_A[m].ravel())
r_Badj_A = stats.pearsonr(comp_B_adj[m].ravel(), comp_A[m].ravel())
r_Biso_Badj = stats.pearsonr(comp_B_iso[m].ravel(), comp_B_adj[m].ravel())
print(f"Pattern r(Isolated B, A) = {r_Biso_A[0]:.3f}")
print(f"Pattern r(Adjacent B, A) = {r_Badj_A[0]:.3f}")
print(f"Pattern r(Isolated B, Adjacent B) = {r_Biso_Badj[0]:.3f}")

# EOF2 and VON stats
print(f"\nEOF2 mean: A={eof2_z[cond_A].mean():+.2f}, B_iso={eof2_z[cond_B_iso].mean():+.2f}, B_adj={eof2_z[cond_B_adj].mean():+.2f}")
print(f"VON mean: A={all_von[cond_A].mean():.1f}, B_iso={all_von[cond_B_iso].mean():.1f}, B_adj={all_von[cond_B_adj].mean():.1f}")

# === 6. Which years have isolated B? ===
iso_years = all_year_tag[cond_B_iso]
yr_counts = pd.Series(iso_years).value_counts().sort_index()
print(f"\nIsolated B by year:\n{yr_counts.to_string()}")
n_years_with_iso = (yr_counts > 0).sum()
print(f"Years with isolated B: {n_years_with_iso}/{len(years)} ({100*n_years_with_iso/len(years):.0f}%)")

# === 7. Meridional profiles ===
lon_prof = (lonw >= 115) & (lonw <= 145)
prof_A = comp_A[:, lon_prof].mean(1)
prof_Biso = comp_B_iso[:, lon_prof].mean(1)
prof_Badj = comp_B_adj[:, lon_prof].mean(1)

# === 8. PLOT ===
print("\n5. Plotting...", flush=True)
fig = plt.figure(figsize=(19, 18))
gs = fig.add_gridspec(3, 3, left=0.05, right=0.95, top=0.93, bottom=0.04,
                       hspace=0.28, wspace=0.18)

lon2d, lat2d = np.meshgrid(lonw, latw)
skip = 4
zlev = np.linspace(-50, 50, 21)
zlev2 = np.linspace(-80, 80, 17)


def setup_map(ax, extent=(-55, 175, 12, 75)):
    ax.set_extent(extent, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
    ax.coastlines("50m", lw=0.5, color="#333")
    ax.set_xticks([-40, 0, 40, 80, 120, 160], crs=PROJ)
    ax.set_yticks([20, 40, 60], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())


# ---- Row 1: Three composites ----
titles_r1 = [
    (f"(a) Blocking mode (A)\nEOF2+ & VON high, N={cond_A.sum()}", comp_A, waf_Ax, waf_Ay, cond_A),
    (f"(b) Isolated Wave Train\nEOF2+ & VON low & >5d from A, N={cond_B_iso.sum()}", comp_B_iso, waf_Bix, waf_Biy, cond_B_iso),
    (f"(c) Adjacent / Transition\nEOF2+ & VON low & ≤2d from A, N={cond_B_adj.sum()}", comp_B_adj, waf_Bax, waf_Bay, cond_B_adj),
]

for ci, (title, comp, wfx, wfy, cond) in enumerate(titles_r1):
    ax = fig.add_subplot(gs[0, ci], projection=PROJ)
    setup_map(ax)
    cf = ax.contourf(lonw, latw, comp, levels=zlev, cmap=CMAP_DIV,
                     extend="both", transform=PROJ)
    sig = np.abs(ttest_comp(all_z5w_anom, cond)) > 2.0
    ax.scatter(lon2d[sig][::5], lat2d[sig][::5], s=0.3, c="k", alpha=0.3,
               transform=PROJ, zorder=3)
    ax.quiver(lonw[::skip], latw[::skip], wfx[::skip, ::skip], wfy[::skip, ::skip],
              transform=PROJ, scale=2.5, width=0.003, color="#222", alpha=0.6, zorder=4)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
    if ci == 2:
        fig.colorbar(cf, ax=ax, orientation="vertical", pad=0.02, shrink=0.7,
                     label="Z500 anomaly (m)")

# ---- Row 2: Z200 composites ----
titles_r2 = [
    (f"(d) Z200: Blocking mode", comp_A_z2, cond_A),
    (f"(e) Z200: Isolated Wave Train", comp_Biso_z2, cond_B_iso),
    (f"(f) Z200: Adjacent / Transition", comp_Badj_z2, cond_B_adj),
]

for ci, (title, comp, cond) in enumerate(titles_r2):
    ax = fig.add_subplot(gs[1, ci], projection=PROJ)
    setup_map(ax)
    cf = ax.contourf(lonw, latw, comp, levels=zlev2, cmap=CMAP_DIV,
                     extend="both", transform=PROJ)
    sig = np.abs(ttest_comp(all_z2w_anom, cond)) > 2.0
    ax.scatter(lon2d[sig][::5], lat2d[sig][::5], s=0.3, c="k", alpha=0.3,
               transform=PROJ, zorder=3)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
    if ci == 2:
        fig.colorbar(cf, ax=ax, orientation="vertical", pad=0.02, shrink=0.7,
                     label="Z200 anomaly (m)")

# ---- Row 3: Diagnostics ----
# (g) Meridional profile
ax = fig.add_subplot(gs[2, 0])
ax.fill_betweenx(latw, 0, prof_A, where=prof_A > 0, color="#B22222", alpha=0.12)
ax.fill_betweenx(latw, 0, prof_Biso, where=prof_Biso > 0, color="#E07A18", alpha=0.12)
ax.plot(prof_A, latw, color="#B22222", lw=2.5, label="A: Blocking")
ax.plot(prof_Biso, latw, color="#E07A18", lw=2.5, label="B: Isolated Wave Train")
ax.plot(prof_Badj, latw, color="#999", lw=2, ls="--", label="B: Adjacent (transition)")
ax.axvline(0, color="#999", ls="--", lw=0.8)
ax.axhline(von_median, color="#666", ls=":", lw=0.8, label=f"VON median ({von_median:.0f}N)")
ax.set_xlabel("Z500 anomaly (m), 115-145E mean")
ax.set_ylabel("Latitude")
ax.set_title("(g) Meridional Z500 profile", loc="left", fontweight="bold", fontsize=10)
ax.legend(fontsize=8, frameon=False)
despine(ax)

# (h) Pattern correlation bar chart + key stats
ax = fig.add_subplot(gs[2, 1])
labels = ["Iso.B vs A", "Adj.B vs A", "Iso.B vs Adj.B"]
r_vals = [r_Biso_A[0], r_Badj_A[0], r_Biso_Badj[0]]
colors = ["#E07A18", "#9E9E9E", "#666"]
bars = ax.barh(labels, r_vals, color=colors, edgecolor="#333", lw=0.8, height=0.5)
for bar, val in zip(bars, r_vals):
    ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
            f"r = {val:.3f}", va="center", fontsize=11, fontweight="bold")
ax.set_xlabel("Spatial pattern correlation")
ax.set_xlim(-0.2, 1.0)
ax.set_title("(h) Pattern similarity", loc="left", fontweight="bold", fontsize=10)

# Add text box with key stats
stats_text = (
    f"EOF2 mean:  A={eof2_z[cond_A].mean():+.2f}  |  Iso.B={eof2_z[cond_B_iso].mean():+.2f}  |  Adj.B={eof2_z[cond_B_adj].mean():+.2f}\n"
    f"VON mean:   A={all_von[cond_A].mean():.1f}N  |  Iso.B={all_von[cond_B_iso].mean():.1f}N  |  Adj.B={all_von[cond_B_adj].mean():.1f}N\n"
    f"Years with Iso.B: {n_years_with_iso}/{len(years)} ({100*n_years_with_iso/len(years):.0f}%)\n"
    f"Iso.B frequency: {cond_B_iso.sum()}/{ndays} JA days ({100*cond_B_iso.sum()/ndays:.1f}%)"
)
ax.text(0.05, -0.25, stats_text, transform=ax.transAxes, fontsize=9,
        family="monospace", va="top",
        bbox=dict(facecolor="#F5F5F5", edgecolor="#999", pad=5))
despine(ax)

# (i) Summary conclusion
ax = fig.add_subplot(gs[2, 2])
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")

conclusion = (
    "CONCLUSION\n"
    "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
)
ax.text(5, 9.5, conclusion, fontsize=13, fontweight="bold", ha="center", va="top",
        family="monospace")

if r_Biso_A[0] < 0.4:
    verdict = (
        "Isolated Wave Train (N={}) shows a\n"
        "DISTINCT spatial pattern from Blocking\n"
        "(pattern r = {:.3f})\n\n"
        "→ TWO INDEPENDENT MODES confirmed\n\n"
        "• Blocking: SAH-WNPSH northward extension\n"
        "  (subtropical origin, dominant)\n\n"
        "• Wave Train: midlatitude Rossby wave\n"
        "  propagation (extratropical origin,\n"
        "  secondary but independent)\n\n"
        "  Occurs in {}/{} years ({}%)"
    ).format(cond_B_iso.sum(), r_Biso_A[0],
             n_years_with_iso, len(years),
             int(100 * n_years_with_iso / len(years)))
    color = "#2E7D32"
elif r_Biso_A[0] < 0.7:
    verdict = (
        "Isolated Wave Train (N={}) shows a\n"
        "PARTIALLY DISTINCT pattern from Blocking\n"
        "(pattern r = {:.3f})\n\n"
        "→ TWO MODES exist but OVERLAP\n\n"
        "• Blocking dominates EOF2\n"
        "• Wave Train contributes independently\n"
        "  but shares some spatial structure\n\n"
        "  Occurs in {}/{} years ({}%)"
    ).format(cond_B_iso.sum(), r_Biso_A[0],
             n_years_with_iso, len(years),
             int(100 * n_years_with_iso / len(years)))
    color = "#E07A18"
else:
    verdict = (
        "Isolated Wave Train (N={}) is\n"
        "NOT DISTINCT from Blocking\n"
        "(pattern r = {:.3f})\n\n"
        "→ SINGLE MODE (Blocking only)\n\n"
        "• Category B is just a weaker\n"
        "  version of Category A"
    ).format(cond_B_iso.sum(), r_Biso_A[0])
    color = "#B22222"

ax.text(5, 6.5, verdict, fontsize=10.5, ha="center", va="top",
        family="monospace", color=color, fontweight="bold",
        bbox=dict(facecolor="white", edgecolor=color, pad=8, lw=2))

ax.set_title("(i) Assessment", loc="left", fontweight="bold", fontsize=11)

fig.suptitle("Isolated Wave Train vs Blocking: are they truly distinct modes?",
             fontsize=16, fontweight="bold", y=0.97)

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/analysis_isolated_B_vs_A.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
print(f"\nSaved to {OUT}/analysis_isolated_B_vs_A.{{png,pdf}}")
