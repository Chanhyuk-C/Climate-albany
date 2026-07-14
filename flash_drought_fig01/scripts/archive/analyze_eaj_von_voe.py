#!/usr/bin/env python3
"""EAJ weakening → VON/VOE northward shift?
When EAJ weakens, does the jet barrier retreat and allow SAH/WNPSH to expand north?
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
from scipy import stats
from scipy.ndimage import gaussian_filter
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from matplotlib.lines import Line2D
from fig_style_refined import apply_style, CMAP_DIV, PROJ, despine

apply_style()
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14})
G = 9.80665
Y0, Y1 = 1982, 2024
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)
SAH_TH, WNP_TH = 12520, 5880


def roll(da):
    return da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")


def detrend_ts(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)


def north_edge(field, latv, lonv, threshold, west, east):
    lm = (lonv >= west) & (lonv <= east)
    rows = (field[:, lm] >= threshold).any(axis=1)
    idx = np.where(rows)[0]
    if len(idx) == 0: return np.nan
    return float(latv[idx[0]] if latv[0] > latv[-1] else latv[idx[-1]])


# ============================================================
# 1. Compute annual VOE, VON, EAJ, and jet/boundary positions
# ============================================================
print("1. Computing VOE, VON, EAJ...", flush=True)
voe_ann, von_ann = [], []
eaj_ann = []  # U200 mean over 100-140E, 30-50N
jet_lat_ann = []  # latitude of max U200 in 100-140E
sah_n_ann, wnp_n_ann = [], []  # northern boundaries
u200_ann = []  # for composites
z5_ann, z2_ann = [], []

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    data = roll(d.z.sel(level=[200, 500], latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()) / G

    # U200 for EAJ (need wind data from Z200 geostrophic approx or load U directly)
    # Actually load U at 200hPa
    if "u" in d:
        u200 = roll(d.u.sel(level=200, latitude=slice(60, 5),
                            time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time")
    else:
        # Compute geostrophic u from Z200
        z200_full = roll(d.z.sel(level=200, latitude=slice(60, 5),
                                  time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time") / G
        lats_g = z200_full.latitude.values
        dlat = np.deg2rad(np.abs(np.diff(lats_g).mean()))
        dz_dy = np.gradient(z200_full.values * 9.81, dlat * 6.371e6, axis=0)
        f = 2 * 7.292e-5 * np.sin(np.deg2rad(lats_g))[:, None]
        f = np.where(np.abs(f) < 1e-6, 1e-6, f)
        u_geo = -dz_dy / f
        u200 = xr.DataArray(u_geo, dims=z200_full.dims, coords=z200_full.coords)

    d.close()
    lats = data.latitude.values; lons = data.longitude.values

    # EAJ: U200 mean over 100-140E, 30-50N
    lat_j = (u200.latitude.values >= 30) & (u200.latitude.values <= 50)
    lon_j = (u200.longitude.values >= 100) & (u200.longitude.values <= 140)
    eaj_val = float(u200.values[np.ix_(lat_j, lon_j)].mean())
    eaj_ann.append(eaj_val)

    # Jet latitude: latitude of max U200 in 100-140E
    u_zonal = u200.values[:, lon_j].mean(axis=1)
    lat_u = u200.latitude.values
    jet_lat_ann.append(float(lat_u[np.argmax(u_zonal)]))

    # U200 field for composites
    u200_ann.append(u200.values)

    # Z500/Z200 for boundaries
    z5_ja = data.sel(level=500).mean("time").values.astype(np.float64)
    z2_ja = data.sel(level=200).mean("time").values.astype(np.float64)
    z5_ann.append(z5_ja)
    z2_ann.append(z2_ja)

    sah_n_ann.append(north_edge(z2_ja, lats, lons, SAH_TH, 115, 145))
    wnp_n_ann.append(north_edge(z5_ja, lats, lons, WNP_TH, 115, 145))

    # VOE/VON (pentad)
    yr_voe, yr_von = [], []
    ps = pd.Timestamp(f"{y}-07-01")
    while ps <= pd.Timestamp(f"{y}-08-26"):
        pe = ps + pd.Timedelta(days=4)
        td = pd.to_datetime(data.time.values); m = (td >= ps) & (td <= pe)
        if m.sum() == 0: ps += pd.Timedelta(days=5); continue
        p = data.isel(time=m).mean("time")
        z2 = p.sel(level=200).values; z5 = p.sel(level=500).values
        overlap = (z2 >= SAH_TH) & (z5 >= WNP_TH)
        lat_v = (lats >= 15) & (lats <= 33); lon_v = (lons >= 105) & (lons <= 145)
        ov_sub = overlap[np.ix_(lat_v, lon_v)]
        wt = np.cos(np.deg2rad(lats[lat_v]))[:, None]
        yr_voe.append(float(np.sum(ov_sub * wt) / np.sum(wt * np.ones_like(ov_sub))) * 100)
        lon_n = (lons >= 115) & (lons <= 145); ov_n = overlap[:, lon_n]
        if ov_n.any():
            rows = ov_n.any(axis=1); idx = np.where(rows)[0]
            yr_von.append(float(lats[idx[0]] if lats[0] > lats[-1] else lats[idx[-1]]))
        else: yr_von.append(np.nan)
        ps += pd.Timedelta(days=5)
    voe_ann.append(np.nanmean(yr_voe)); von_ann.append(np.nanmean(yr_von))

print("   Done.                    ")

voe_ann = np.array(voe_ann); von_ann = np.array(von_ann)
eaj_ann = np.array(eaj_ann); jet_lat_ann = np.array(jet_lat_ann)
sah_n_ann = np.array(sah_n_ann); wnp_n_ann = np.array(wnp_n_ann)
z5_ann = np.array(z5_ann); z2_ann = np.array(z2_ann)
u200_ann = np.array(u200_ann)

# Detrend & standardize
voe_z = detrend_ts(years, voe_ann); voe_z = (voe_z - np.nanmean(voe_z)) / np.nanstd(voe_z, ddof=1)
von_z = detrend_ts(years, von_ann); von_z = (von_z - np.nanmean(von_z)) / np.nanstd(von_z, ddof=1)
eaj_z = detrend_ts(years, eaj_ann); eaj_z = (eaj_z - np.nanmean(eaj_z)) / np.nanstd(eaj_z, ddof=1)
jet_z = detrend_ts(years, jet_lat_ann); jet_z = (jet_z - np.nanmean(jet_z)) / np.nanstd(jet_z, ddof=1)
sah_n_z = detrend_ts(years, sah_n_ann); sah_n_z = (sah_n_z - np.nanmean(sah_n_z)) / np.nanstd(sah_n_z, ddof=1)
wnp_n_z = detrend_ts(years, wnp_n_ann); wnp_n_z = (wnp_n_z - np.nanmean(wnp_n_z)) / np.nanstd(wnp_n_z, ddof=1)

# ============================================================
# 2. Correlations
# ============================================================
print("\n=== Correlations (detrended) ===")
fv = np.isfinite(voe_z) & np.isfinite(von_z) & np.isfinite(eaj_z)

pairs = [
    ("EAJ", "VON", eaj_z, von_z),
    ("EAJ", "VOE", eaj_z, voe_z),
    ("EAJ", "SAH_N", eaj_z, sah_n_z),
    ("EAJ", "WNPSH_N", eaj_z, wnp_n_z),
    ("EAJ", "Jet_lat", eaj_z, jet_z),
    ("VON", "VOE", von_z, voe_z),
    ("Jet_lat", "VON", jet_z, von_z),
    ("Jet_lat", "SAH_N", jet_z, sah_n_z),
    ("Jet_lat", "WNPSH_N", jet_z, wnp_n_z),
]
for n1, n2, v1, v2 in pairs:
    m = np.isfinite(v1) & np.isfinite(v2)
    if m.sum() > 10:
        r, p = stats.pearsonr(v1[m], v2[m])
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"  r({n1}, {n2}) = {r:+.3f} {sig} (p={p:.4f})")

# Partial: VON ~ EAJ | VOE
from numpy.linalg import lstsq
m = np.isfinite(eaj_z) & np.isfinite(von_z) & np.isfinite(voe_z)
res_von = von_z[m] - np.polyval(np.polyfit(voe_z[m], von_z[m], 1), voe_z[m])
res_eaj = eaj_z[m] - np.polyval(np.polyfit(voe_z[m], eaj_z[m], 1), voe_z[m])
pr = stats.pearsonr(res_von, res_eaj)
print(f"\n  partial r(EAJ, VON | VOE) = {pr[0]:+.3f} (p={pr[1]:.4f})")

# ============================================================
# 3. Weak EAJ composites
# ============================================================
print("\n3. Composites...", flush=True)
eaj_weak = eaj_z <= np.percentile(eaj_z, 33)  # bottom tercile = weak jet
eaj_strong = eaj_z >= np.percentile(eaj_z, 67)

# U200 composites
u200_clim = np.nanmean(u200_ann, 0)
u200_weak = np.nanmean(u200_ann[eaj_weak], 0)
u200_strong = np.nanmean(u200_ann[eaj_strong], 0)

# Z500/Z200 composites
z5c = np.nanmean(z5_ann, 0); z2c = np.nanmean(z2_ann, 0)
z5_weak = np.nanmean(z5_ann[eaj_weak], 0); z2_weak = np.nanmean(z2_ann[eaj_weak], 0)
z5_strong = np.nanmean(z5_ann[eaj_strong], 0); z2_strong = np.nanmean(z2_ann[eaj_strong], 0)

# Boundary positions
print(f"\nWeak EAJ (N={eaj_weak.sum()}):")
print(f"  SAH_N mean: {sah_n_ann[eaj_weak].mean():.1f}N  (clim: {sah_n_ann.mean():.1f}N, shift: {sah_n_ann[eaj_weak].mean()-sah_n_ann.mean():+.1f})")
print(f"  WNPSH_N mean: {wnp_n_ann[eaj_weak].mean():.1f}N  (clim: {wnp_n_ann.mean():.1f}N, shift: {wnp_n_ann[eaj_weak].mean()-wnp_n_ann.mean():+.1f})")
print(f"  VON mean: {von_ann[eaj_weak].mean():.1f}N  (clim: {np.nanmean(von_ann):.1f}N)")
print(f"  VOE mean: {voe_ann[eaj_weak].mean():.1f}%  (clim: {voe_ann.mean():.1f}%)")
print(f"  Jet lat mean: {jet_lat_ann[eaj_weak].mean():.1f}N")

print(f"\nStrong EAJ (N={eaj_strong.sum()}):")
print(f"  SAH_N mean: {sah_n_ann[eaj_strong].mean():.1f}N")
print(f"  WNPSH_N mean: {wnp_n_ann[eaj_strong].mean():.1f}N")
print(f"  VON mean: {von_ann[eaj_strong].mean():.1f}N")
print(f"  VOE mean: {voe_ann[eaj_strong].mean():.1f}%")
print(f"  Jet lat mean: {jet_lat_ann[eaj_strong].mean():.1f}N")

# ============================================================
# 4. PLOT
# ============================================================
print("\n4. Plotting...", flush=True)

def circ_map(ax, extent=(85, 160, 10, 55)):
    ax.set_extent(extent, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
    ax.coastlines("50m", lw=0.55)
    ax.set_xticks([90, 110, 130, 150], crs=PROJ)
    ax.set_yticks([15, 25, 35, 45], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())

fig = plt.figure(figsize=(17, 14))
gs = fig.add_gridspec(2, 3, left=0.06, right=0.95, top=0.92, bottom=0.06,
                       hspace=0.30, wspace=0.25)
u_lats = u200.latitude.values
u_lons = u200.longitude.values

# (a) Weak EAJ: Z500 anom + SAH/WNPSH + jet
ax = fig.add_subplot(gs[0, 0], projection=PROJ)
circ_map(ax)
zlev = np.linspace(-20, 20, 11)
cf = ax.contourf(lons, lats, z5_weak - z5c, levels=zlev, cmap=CMAP_DIV,
                 extend="both", transform=PROJ)
# SAH/WNPSH boundaries
ax.contour(lons, lats, z5c, levels=[WNP_TH], colors="#6A3D9A", linewidths=1.3,
           linestyles="--", transform=PROJ)
ax.contour(lons, lats, z5_weak, levels=[WNP_TH], colors="#6A3D9A", linewidths=2.8,
           transform=PROJ)
ax.contour(lons, lats, z2c, levels=[SAH_TH], colors="#E07A18", linewidths=1.3,
           linestyles="--", transform=PROJ)
ax.contour(lons, lats, z2_weak, levels=[SAH_TH], colors="#E07A18", linewidths=2.8,
           transform=PROJ)
# Jet position (U200 contours)
ax.contour(u_lons, u_lats, u200_clim, levels=[20, 30], colors="#333",
           linewidths=1, linestyles="--", transform=PROJ, alpha=0.5)
ax.contour(u_lons, u_lats, u200_weak, levels=[20, 30], colors="#333",
           linewidths=2, transform=PROJ)
ax.set_title(f"(a) Weak EAJ (N={eaj_weak.sum()})\nZ500 anom + boundaries + jet",
             loc="left", fontweight="bold")
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.75,
             aspect=25, label="Z500 anomaly (m)")

# (b) Strong EAJ
ax = fig.add_subplot(gs[0, 1], projection=PROJ)
circ_map(ax)
cf = ax.contourf(lons, lats, z5_strong - z5c, levels=zlev, cmap=CMAP_DIV,
                 extend="both", transform=PROJ)
ax.contour(lons, lats, z5c, levels=[WNP_TH], colors="#6A3D9A", linewidths=1.3,
           linestyles="--", transform=PROJ)
ax.contour(lons, lats, z5_strong, levels=[WNP_TH], colors="#6A3D9A", linewidths=2.8,
           transform=PROJ)
ax.contour(lons, lats, z2c, levels=[SAH_TH], colors="#E07A18", linewidths=1.3,
           linestyles="--", transform=PROJ)
ax.contour(lons, lats, z2_strong, levels=[SAH_TH], colors="#E07A18", linewidths=2.8,
           transform=PROJ)
ax.contour(u_lons, u_lats, u200_clim, levels=[20, 30], colors="#333",
           linewidths=1, linestyles="--", transform=PROJ, alpha=0.5)
ax.contour(u_lons, u_lats, u200_strong, levels=[20, 30], colors="#333",
           linewidths=2, transform=PROJ)
ax.set_title(f"(b) Strong EAJ (N={eaj_strong.sum()})\nZ500 anom + boundaries + jet",
             loc="left", fontweight="bold")
fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.75,
             aspect=25, label="Z500 anomaly (m)")

# (c) Scatter: EAJ vs VON/VOE
ax = fig.add_subplot(gs[0, 2])
ax.scatter(eaj_z, von_z, s=35, c="#B22222", alpha=0.6, label="VON", edgecolors="#333", lw=0.5)
ax.scatter(eaj_z, voe_z, s=35, c="#E07A18", alpha=0.6, label="VOE", edgecolors="#333", lw=0.5,
           marker="s")
# Regression lines
for v, c, n in [(von_z, "#B22222", "VON"), (voe_z, "#E07A18", "VOE")]:
    m = np.isfinite(eaj_z) & np.isfinite(v)
    sl, ic, r, p, _ = stats.linregress(eaj_z[m], v[m])
    xf = np.linspace(-3, 3, 50)
    ax.plot(xf, sl * xf + ic, color=c, lw=2)
    sig = "*" if p < 0.05 else ""
    ax.text(0.95 if n == "VON" else 0.95, 0.95 if n == "VON" else 0.85,
            f"r(EAJ,{n})={r:+.2f}{sig}",
            transform=ax.transAxes, ha="right", va="top", fontsize=11,
            fontweight="bold", color=c)
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.axvline(0, color="#999", ls="--", lw=0.8)
ax.set_xlabel("EAJ (SD, + = strong jet)")
ax.set_ylabel("VOE / VON (SD)")
ax.set_title("(c) EAJ vs VOE/VON", loc="left", fontweight="bold")
ax.legend(fontsize=10, frameon=True)
despine(ax)

# (d) Bar chart: boundary positions by EAJ category
ax = fig.add_subplot(gs[1, 0])
cats = ["Weak EAJ", "Climatology", "Strong EAJ"]
sah_vals = [sah_n_ann[eaj_weak].mean(), sah_n_ann.mean(), sah_n_ann[eaj_strong].mean()]
wnp_vals = [wnp_n_ann[eaj_weak].mean(), wnp_n_ann.mean(), wnp_n_ann[eaj_strong].mean()]
jet_vals = [jet_lat_ann[eaj_weak].mean(), jet_lat_ann.mean(), jet_lat_ann[eaj_strong].mean()]
x = np.arange(3); w = 0.25
ax.bar(x - w, sah_vals, w, color="#E07A18", alpha=0.7, label="SAH north", edgecolor="#333", lw=0.8)
ax.bar(x, wnp_vals, w, color="#6A3D9A", alpha=0.7, label="WNPSH north", edgecolor="#333", lw=0.8)
ax.bar(x + w, jet_vals, w, color="#333", alpha=0.5, label="Jet latitude", edgecolor="#333", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=12)
ax.set_ylabel("Latitude (deg N)")
ax.set_title("(d) SAH/WNPSH/Jet position by EAJ strength", loc="left", fontweight="bold")
ax.legend(fontsize=10, frameon=True)
despine(ax)

# (e) Scatter: EAJ vs SAH_N and WNPSH_N
ax = fig.add_subplot(gs[1, 1])
for v, c, n in [(sah_n_z, "#E07A18", "SAH north"), (wnp_n_z, "#6A3D9A", "WNPSH north")]:
    m = np.isfinite(eaj_z) & np.isfinite(v)
    ax.scatter(eaj_z[m], v[m], s=30, c=c, alpha=0.6, label=n, edgecolors="#333", lw=0.5)
    sl, ic, r, p, _ = stats.linregress(eaj_z[m], v[m])
    xf = np.linspace(-3, 3, 50)
    ax.plot(xf, sl * xf + ic, color=c, lw=2)
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    ax.text(0.05, 0.95 if n.startswith("SAH") else 0.85,
            f"r(EAJ,{n})={r:+.2f}{sig}", transform=ax.transAxes, va="top",
            fontsize=11, fontweight="bold", color=c)
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.axvline(0, color="#999", ls="--", lw=0.8)
ax.set_xlabel("EAJ (SD, + = strong jet)")
ax.set_ylabel("Northern boundary (SD)")
ax.set_title("(e) EAJ vs SAH/WNPSH northern edge", loc="left", fontweight="bold")
ax.legend(fontsize=10, frameon=True)
despine(ax)

# (f) Schematic interpretation
ax = fig.add_subplot(gs[1, 2])
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
bx = dict(boxstyle="round,pad=0.5", lw=2)
ax.text(1.5, 6.5, "EAJ\nweakens", fontsize=13, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#E0E0E0", edgecolor="#333")})
ax.annotate("", xy=(4, 6.5), xytext=(2.8, 6.5),
            arrowprops=dict(arrowstyle="-|>", color="#333", lw=3))
ax.text(5.5, 6.5, "Jet barrier\nretreats north", fontsize=11, fontweight="bold",
        va="center", ha="center", color="#555")
ax.annotate("", xy=(5.5, 5.2), xytext=(5.5, 5.8),
            arrowprops=dict(arrowstyle="-|>", color="#333", lw=2.5))
ax.text(5.5, 4.5, "SAH + WNPSH\nexpand north", fontsize=12, fontweight="bold",
        va="center", ha="center",
        bbox={**bx, **dict(facecolor="#FFCDD2", edgecolor="#B22222")})
ax.annotate("", xy=(3.5, 3.2), xytext=(4.5, 3.8),
            arrowprops=dict(arrowstyle="-|>", color="#E07A18", lw=2))
ax.annotate("", xy=(7.5, 3.2), xytext=(6.5, 3.8),
            arrowprops=dict(arrowstyle="-|>", color="#B22222", lw=2))
ax.text(2.5, 2.5, "VOE\n(overlap\nshifts north?)", fontsize=11, fontweight="bold",
        va="center", ha="center", color="#E07A18",
        bbox={**bx, **dict(facecolor="#FFE0B2", edgecolor="#E07A18")})
ax.text(8, 2.5, "VON ↑\n(northward\nextension)", fontsize=11, fontweight="bold",
        va="center", ha="center", color="#B22222",
        bbox={**bx, **dict(facecolor="#FFEBEE", edgecolor="#B22222")})
ax.set_title("(f) Hypothesis: EAJ → northward expansion", loc="left", fontweight="bold")

fig.suptitle("Does EAJ weakening drive SAH/WNPSH northward expansion (VON)?",
             fontsize=16, fontweight="bold", y=0.97)

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/analysis_EAJ_VON_mechanism.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    print(f"Saved: analysis_EAJ_VON_mechanism.{ext}")
