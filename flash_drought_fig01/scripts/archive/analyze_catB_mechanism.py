#!/usr/bin/env python3
"""What drives Category B (EOF2+ but VON low = detached high)?
Compare A vs B on wide domain: Z500, Z200 (jet), wave activity.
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


def roll_wide(da):
    """Roll to -60..180E, 10-80N for wide domain."""
    return (da.assign_coords(longitude=((da.longitude + 180) % 360) - 180)
            .sortby("longitude").sel(longitude=slice(-60, 180), latitude=slice(80, 10))
            .sortby("latitude"))


def roll_ea(da):
    """90-160E, 15-60N for VON detection."""
    return (da.assign_coords(longitude=((da.longitude + 180) % 360) - 180)
            .sortby("longitude").sel(longitude=slice(90, 160), latitude=slice(60, 15))
            .sortby("latitude"))


def roll_eof(da):
    """90-150E, 15-60N for EOF2 projection."""
    return (da.assign_coords(longitude=((da.longitude + 180) % 360) - 180)
            .sortby("longitude").sel(longitude=slice(90, 150), latitude=slice(60, 15))
            .sortby("latitude"))


def von_edge(z2, z5, latv, lonv):
    lm = (lonv >= 115) & (lonv <= 145)
    rows = ((z2[:, lm] >= SAH_TH) & (z5[:, lm] >= WNP_TH)).any(axis=1)
    idx = np.where(rows)[0]
    return np.nan if len(idx) == 0 else float(latv[idx[-1]])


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
pat = (pc @ flat / (pc @ pc)).reshape(ny, nx)
la_eof, lo_eof = ann.lat.values, ann.lon.values
if np.nanmean(pat[np.ix_((la_eof >= 30) & (la_eof <= 42),
                          (lo_eof >= 120) & (lo_eof <= 145))]) < 0:
    pat = -pat

# === 2. Load daily JA data: wide domain Z500, Z200 ===
print("2. Loading daily data (wide domain)...", flush=True)

# Build DOY climatology first (EOF domain only, for projection)
doy_z500_eof = {}
for y in years:
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    z5e = roll_eof(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G).load()
    d.close()
    for k, dt in enumerate(pd.to_datetime(z5e.time.values)):
        key = dt.strftime("%m-%d")
        if key not in doy_z500_eof:
            doy_z500_eof[key] = []
        doy_z500_eof[key].append(z5e.isel(time=k).values)

doy_clim_eof = {k: np.mean(v, axis=0) for k, v in doy_z500_eof.items()}
# Trend info
doy_trend_eof = {}
for key, vals in doy_z500_eof.items():
    arr = np.array(vals)
    yrs_arr = np.array(years[:len(arr)], dtype=float)
    ym = yrs_arr.mean()
    y0 = yrs_arr - ym
    slope = np.tensordot(y0, arr - arr.mean(0), axes=(0, 0)) / np.sum(y0**2)
    doy_trend_eof[key] = (arr.mean(0), slope, ym)

# Now load wide domain Z500 + Z200 for all years
doy_z500w = {}
doy_z200w = {}
all_z500w = []
all_z200w = []
all_eof2 = []
all_von = []

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    # Wide domain
    z5w = roll_wide(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G).load()
    z2w = roll_wide(d.z.sel(level=200, time=slice(f"{y}-07-01", f"{y}-08-31")) / G).load()
    # EOF domain
    z5e = roll_eof(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G).load()
    # EA domain for VON
    z5ea = roll_ea(d.z.sel(level=500, time=slice(f"{y}-07-01", f"{y}-08-31")) / G).load()
    z2ea = roll_ea(d.z.sel(level=200, time=slice(f"{y}-07-01", f"{y}-08-31")) / G).load()
    d.close()

    latv_ea = z5ea.latitude.values
    lonv_ea = z5ea.longitude.values
    dates_y = pd.to_datetime(z5w.time.values)

    for k, dt in enumerate(dates_y):
        key = dt.strftime("%m-%d")

        # Wide domain fields
        z5w_v = z5w.isel(time=k).values
        z2w_v = z2w.isel(time=k).values
        if key not in doy_z500w:
            doy_z500w[key] = []
        doy_z500w[key].append(z5w_v)
        if key not in doy_z200w:
            doy_z200w[key] = []
        doy_z200w[key].append(z2w_v)

        all_z500w.append(z5w_v)
        all_z200w.append(z2w_v)

        # EOF2 projection
        z5e_v = z5e.isel(time=k).values
        if key in doy_trend_eof:
            clim, slope, ym = doy_trend_eof[key]
            expected = clim + slope * (y - ym)
        else:
            expected = doy_clim_eof.get(key, np.zeros_like(z5e_v))
        anom_eof = z5e_v - expected
        proj = np.nansum(anom_eof * pat) / np.nansum(pat**2)
        all_eof2.append(proj)

        # VON
        z5ea_v = z5ea.isel(time=k).values
        z2ea_v = z2ea.isel(time=k).values
        von = von_edge(z2ea_v, z5ea_v, latv_ea, lonv_ea)
        all_von.append(von)

print("   Done.                          ")

latw = z5w.latitude.values
lonw = z5w.longitude.values

all_z500w = np.array(all_z500w)
all_z200w = np.array(all_z200w)
all_eof2 = np.array(all_eof2)
all_von = np.array(all_von)

# DOY climatology (wide domain)
doy_z500w_clim = {k: np.mean(v, axis=0) for k, v in doy_z500w.items()}
doy_z200w_clim = {k: np.mean(v, axis=0) for k, v in doy_z200w.items()}

# Anomalies
print("3. Computing anomalies...", flush=True)
all_z500w_anom = np.zeros_like(all_z500w)
all_z200w_anom = np.zeros_like(all_z200w)
idx = 0
for y in years:
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    dates_y = pd.to_datetime(d.time.sel(time=slice(f"{y}-07-01", f"{y}-08-31")).values)
    d.close()
    for dt in dates_y:
        key = dt.strftime("%m-%d")
        all_z500w_anom[idx] = all_z500w[idx] - doy_z500w_clim[key]
        all_z200w_anom[idx] = all_z200w[idx] - doy_z200w_clim[key]
        idx += 1

# Standardize EOF2
eof2_mu, eof2_sd = all_eof2.mean(), all_eof2.std(ddof=1)
eof2_z = (all_eof2 - eof2_mu) / eof2_sd

# === 3. Categories ===
print("4. Conditional composites...", flush=True)
valid = np.isfinite(all_von) & np.isfinite(eof2_z)
von_median = np.nanmedian(all_von[valid])
thresh_eof2 = 0.5

cond_A = valid & (eof2_z >= thresh_eof2) & (all_von >= von_median)  # extension
cond_B = valid & (eof2_z >= thresh_eof2) & (all_von < von_median)   # detached

print(f"   A (extension): N={cond_A.sum()}")
print(f"   B (detached):  N={cond_B.sum()}")

# Composites
comp_z500_A = np.nanmean(all_z500w_anom[cond_A], axis=0)
comp_z500_B = np.nanmean(all_z500w_anom[cond_B], axis=0)
comp_z200_A = np.nanmean(all_z200w_anom[cond_A], axis=0)
comp_z200_B = np.nanmean(all_z200w_anom[cond_B], axis=0)

# Absolute Z200 for jet (wind ~ gradient of Z200)
comp_z200_abs_A = np.nanmean(all_z200w[cond_A], axis=0)
comp_z200_abs_B = np.nanmean(all_z200w[cond_B], axis=0)
comp_z200_abs_clim = np.nanmean(all_z200w[valid], axis=0)

# t-test for significance
def ttest_comp(data, cond):
    sub = data[cond]
    t = sub.mean(0) / (sub.std(0, ddof=1) / np.sqrt(sub.shape[0]))
    return t

tval_z500_A = ttest_comp(all_z500w_anom, cond_A)
tval_z500_B = ttest_comp(all_z500w_anom, cond_B)
tval_z200_A = ttest_comp(all_z200w_anom, cond_A)
tval_z200_B = ttest_comp(all_z200w_anom, cond_B)

# Difference B - A
diff_z500 = comp_z500_B - comp_z500_A
diff_z200 = comp_z200_B - comp_z200_A

# Approximate t-test for difference (Welch)
nA, nB = cond_A.sum(), cond_B.sum()
var_A = all_z500w_anom[cond_A].var(0, ddof=1)
var_B = all_z500w_anom[cond_B].var(0, ddof=1)
t_diff_z500 = diff_z500 / np.sqrt(var_A / nA + var_B / nB)

var_A2 = all_z200w_anom[cond_A].var(0, ddof=1)
var_B2 = all_z200w_anom[cond_B].var(0, ddof=1)
t_diff_z200 = diff_z200 / np.sqrt(var_A2 / nA + var_B2 / nB)

# === 4. PLOT ===
print("5. Plotting...", flush=True)
fig = plt.figure(figsize=(18, 16))
gs = fig.add_gridspec(3, 3, left=0.05, right=0.94, top=0.93, bottom=0.04,
                       hspace=0.28, wspace=0.12)

def setup_wide_map(ax):
    ax.set_extent([-55, 175, 12, 78], crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
    ax.coastlines("50m", lw=0.5)
    ax.set_xticks([-40, 0, 40, 80, 120, 160], crs=PROJ)
    ax.set_yticks([20, 40, 60], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())

zlev = np.linspace(-50, 50, 21)
zlev2 = np.linspace(-80, 80, 17)

panels = [
    # row 0: Z500 anomaly
    (0, 0, comp_z500_A, tval_z500_A, zlev,
     f"(a) Z500 anom: A (extension)\nEOF2+ & VON high, N={cond_A.sum()}"),
    (0, 1, comp_z500_B, tval_z500_B, zlev,
     f"(b) Z500 anom: B (detached)\nEOF2+ & VON low, N={cond_B.sum()}"),
    (0, 2, diff_z500, t_diff_z500, zlev,
     "(c) Z500 diff: B minus A"),
    # row 1: Z200 anomaly
    (1, 0, comp_z200_A, tval_z200_A, zlev2,
     "(d) Z200 anom: A (extension)"),
    (1, 1, comp_z200_B, tval_z200_B, zlev2,
     "(e) Z200 anom: B (detached)"),
    (1, 2, diff_z200, t_diff_z200, zlev2,
     "(f) Z200 diff: B minus A"),
]

lon2d, lat2d = np.meshgrid(lonw, latw)

for row, col, data, tval, lev, title in panels:
    ax = fig.add_subplot(gs[row, col], projection=PROJ)
    setup_wide_map(ax)
    cf = ax.contourf(lonw, latw, data, levels=lev, cmap=CMAP_DIV,
                     extend="both", transform=PROJ)

    # Significance stippling
    sig = np.abs(tval) > 2.0
    if sig.any():
        ax.scatter(lon2d[sig][::4], lat2d[sig][::4], s=0.3, c="k",
                   alpha=0.35, transform=PROJ, zorder=3)

    # Korea box
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((120, 33), 25, 9, linewidth=1.5, edgecolor="#B22222",
                            facecolor="none", transform=PROJ, zorder=5))

    ax.set_title(title, loc="left", fontweight="bold", fontsize=10)

    if col == 2:
        unit = "Z500 (m)" if row == 0 else "Z200 (m)"
        fig.colorbar(cf, ax=ax, orientation="vertical", pad=0.02, shrink=0.7,
                     aspect=20, label=unit)

# --- Row 2: Z200 absolute (jet stream) + meridional profiles ---
# (g) Z200 absolute: A vs B vs clim (zonal wind proxy via meridional gradient)
ax = fig.add_subplot(gs[2, 0], projection=PROJ)
setup_wide_map(ax)
# Show Z200 contours for clim, A, B
clevs_z2 = np.arange(12200, 12700, 40)
cs_clim = ax.contour(lonw, latw, gaussian_filter(comp_z200_abs_clim, sigma=1.5),
                      levels=clevs_z2, colors="#666", linewidths=0.8, linestyles="--",
                      transform=PROJ)
cs_A = ax.contour(lonw, latw, gaussian_filter(comp_z200_abs_A, sigma=1.5),
                   levels=clevs_z2, colors="#B22222", linewidths=1.5, transform=PROJ)
cs_B = ax.contour(lonw, latw, gaussian_filter(comp_z200_abs_B, sigma=1.5),
                   levels=clevs_z2, colors="#E07A18", linewidths=1.5, transform=PROJ)
# SAH threshold
ax.contour(lonw, latw, gaussian_filter(comp_z200_abs_clim, sigma=1.5),
           levels=[SAH_TH], colors="#666", linewidths=2, linestyles="--", transform=PROJ)
ax.contour(lonw, latw, gaussian_filter(comp_z200_abs_A, sigma=1.5),
           levels=[SAH_TH], colors="#B22222", linewidths=2.5, transform=PROJ)
ax.contour(lonw, latw, gaussian_filter(comp_z200_abs_B, sigma=1.5),
           levels=[SAH_TH], colors="#E07A18", linewidths=2.5, transform=PROJ)
from matplotlib.lines import Line2D
ax.legend(handles=[
    Line2D([0], [0], color="#B22222", lw=2, label="A (extension)"),
    Line2D([0], [0], color="#E07A18", lw=2, label="B (detached)"),
    Line2D([0], [0], color="#666", lw=1.2, ls="--", label="Climatology"),
], loc="lower left", fontsize=8, frameon=True)
ax.set_title("(g) Z200 absolute: A vs B vs clim\n(SAH boundary = thick contour at 12520)",
             loc="left", fontweight="bold", fontsize=10)

# (h) Meridional profile Z500 (100-150E mean)
ax = fig.add_subplot(gs[2, 1])
lm = (lonw >= 100) & (lonw <= 150)
prof_A = comp_z500_A[:, lm].mean(axis=1)
prof_B = comp_z500_B[:, lm].mean(axis=1)
prof_diff = diff_z500[:, lm].mean(axis=1)
ax.fill_betweenx(latw, 0, prof_A, where=prof_A > 0, color="#B22222", alpha=0.15)
ax.fill_betweenx(latw, 0, prof_B, where=prof_B > 0, color="#E07A18", alpha=0.15)
ax.plot(prof_A, latw, color="#B22222", lw=2.5, label="A (extension)")
ax.plot(prof_B, latw, color="#E07A18", lw=2.5, label="B (detached)")
ax.plot(prof_diff, latw, color="#333", lw=2, ls="--", label="B minus A")
ax.axvline(0, color="#999", lw=0.8, ls="--")
ax.axhline(von_median, color="#999", ls=":", lw=0.8, label=f"VON median ({von_median:.0f}N)")
ax.set_xlabel("Z500 anomaly (m), 100-150E mean")
ax.set_ylabel("Latitude")
ax.set_title("(h) Meridional Z500 profile\n(100-150E average)", loc="left",
             fontweight="bold", fontsize=10)
ax.legend(fontsize=8, frameon=False)
despine(ax)

# (i) Zonal profile at 35N (Korea latitude)
ax = fig.add_subplot(gs[2, 2])
lat_idx = np.argmin(np.abs(latw - 35))
zonal_A_z5 = comp_z500_A[lat_idx, :]
zonal_B_z5 = comp_z500_B[lat_idx, :]
zonal_A_z2 = comp_z200_A[lat_idx, :] / 3  # scale for visibility
zonal_B_z2 = comp_z200_B[lat_idx, :] / 3
ax.plot(lonw, zonal_A_z5, color="#B22222", lw=2, label="A: Z500")
ax.plot(lonw, zonal_B_z5, color="#E07A18", lw=2, label="B: Z500")
ax.plot(lonw, comp_z200_A[lat_idx, :] / 3, color="#B22222", lw=1.5, ls="--",
        label="A: Z200/3")
ax.plot(lonw, comp_z200_B[lat_idx, :] / 3, color="#E07A18", lw=1.5, ls="--",
        label="B: Z200/3")
ax.axhline(0, color="#999", lw=0.8, ls="--")
ax.axvspan(115, 145, color="#ccc", alpha=0.3, label="VON corridor")
ax.set_xlabel("Longitude")
ax.set_ylabel("Anomaly (m)")
ax.set_title(f"(i) Zonal profile at {latw[lat_idx]:.0f}N\n(Korea latitude)",
             loc="left", fontweight="bold", fontsize=10)
ax.legend(fontsize=7, frameon=False, ncol=2)
ax.set_xlim(-55, 175)
despine(ax)

fig.suptitle("Category B mechanism: what drives detached high (EOF2+ without VON)?",
             fontsize=15, fontweight="bold")

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/analysis_catB_mechanism.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
print(f"\nSaved to {OUT}/analysis_catB_mechanism.{{png,pdf}}")

# Print key diagnostics
print(f"\n=== Key diagnostics ===")
# Where is the Z500 anomaly center for B?
peak_lat_B = latw[np.unravel_index(np.nanargmax(comp_z500_B), comp_z500_B.shape)[0]]
peak_lon_B = lonw[np.unravel_index(np.nanargmax(comp_z500_B), comp_z500_B.shape)[1]]
print(f"B Z500 anomaly peak: {peak_lat_B:.0f}N, {peak_lon_B:.0f}E")

peak_lat_A = latw[np.unravel_index(np.nanargmax(comp_z500_A), comp_z500_A.shape)[0]]
peak_lon_A = lonw[np.unravel_index(np.nanargmax(comp_z500_A), comp_z500_A.shape)[1]]
print(f"A Z500 anomaly peak: {peak_lat_A:.0f}N, {peak_lon_A:.0f}E")

# B-A difference: where is the key upstream signal?
peak_lat_d = latw[np.unravel_index(np.nanargmax(diff_z500), diff_z500.shape)[0]]
peak_lon_d = lonw[np.unravel_index(np.nanargmax(diff_z500), diff_z500.shape)[1]]
trough_lat_d = latw[np.unravel_index(np.nanargmin(diff_z500), diff_z500.shape)[0]]
trough_lon_d = lonw[np.unravel_index(np.nanargmin(diff_z500), diff_z500.shape)[1]]
print(f"B-A Z500 diff max (ridge): {peak_lat_d:.0f}N, {peak_lon_d:.0f}E ({diff_z500.max():.1f}m)")
print(f"B-A Z500 diff min (trough): {trough_lat_d:.0f}N, {trough_lon_d:.0f}E ({diff_z500.min():.1f}m)")

# Check wave-like pattern along 35-50N
lat_band = (latw >= 35) & (latw <= 50)
zonal_diff = diff_z500[lat_band, :].mean(axis=0)
print(f"\nB-A zonal anomaly at 35-50N:")
for lo_check in [-40, -20, 0, 20, 40, 60, 80, 100, 120, 140, 160]:
    li = np.argmin(np.abs(lonw - lo_check))
    print(f"  {lo_check:4d}E: {zonal_diff[li]:+.1f}m")
