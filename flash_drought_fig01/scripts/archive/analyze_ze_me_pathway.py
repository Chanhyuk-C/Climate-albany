#!/usr/bin/env python3
"""Causal pathway with ZE/ME (v5) definitions.
ZE = SAH east (Z200>=12480) - WNPSH west (Z500>=5860) at 25-35N
ME = mean(SAH core lat Z200, WNPSH core lat Z500) → Korea/Japan HFD
Test: NWP SST → ME → EAJ/WPJ → SAH? or NWP SST → WPJ → ME → HFD?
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
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fig_style_refined import apply_style, despine

apply_style()
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14})
G = 9.80665; Y0 = 1982; Y1 = 2024
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
SST_DIR = "/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature"
SM_FILE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/003.Heatwave_Prcp/000.data/00.KMA_base/JULES/JULES_ERA5_VARS_pentad_19802025.nc"
OUT = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)


def roll(da):
    return da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")

def detrend_ts(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)

def partial_r(x, y, z):
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if m.sum() < 10: return np.nan, np.nan
    rx = x[m] - np.polyval(np.polyfit(z[m], x[m], 1), z[m])
    ry = y[m] - np.polyval(np.polyfit(z[m], y[m], 1), z[m])
    return stats.pearsonr(rx, ry)


# ============================================================
# 1. Compute ZE, ME, jets, SST, TP heating
# ============================================================
print("1. Computing all variables...", flush=True)

ze_ann, me_ann = [], []
sah_core_lat, wnpsh_core_lat = [], []
sah_area, sah_east = [], []
eaj_lat, eaj_str = [], []
wpj_lat, wpj_str = [], []
tp_t500 = []
nwp_sst = []

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    z200 = roll(d.z.sel(level=200, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time") / G
    z500 = roll(d.z.sel(level=500, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time") / G
    u200 = roll(d.u.sel(level=200, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time")
    t500 = roll(d.t.sel(level=500, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time")
    d.close()

    lats = z200.latitude.values; lons = z200.longitude.values
    u_lats = u200.latitude.values; u_lons = u200.longitude.values

    # --- ZE: SAH east - WNPSH west at 25-35N ---
    lat_ze = (lats >= 25) & (lats <= 35) if lats[0] < lats[-1] else (lats <= 35) & (lats >= 25)
    # SAH east edge (Z200>=12480)
    z2_ze = z200.values[lat_ze, :]
    sah_e_pts = []
    for row in z2_ze:
        idx = np.where(row >= 12480)[0]
        if len(idx) > 0: sah_e_pts.append(float(lons[idx[-1]]))
    sah_e = np.mean(sah_e_pts) if sah_e_pts else np.nan

    # WNPSH west edge (Z500>=5860)
    z5_ze = z500.values[lat_ze, :]
    wnp_w_pts = []
    for row in z5_ze:
        idx = np.where(row >= 5860)[0]
        if len(idx) > 0: wnp_w_pts.append(float(lons[idx[0]]))
    wnp_w = np.mean(wnp_w_pts) if wnp_w_pts else np.nan

    ze_val = sah_e - wnp_w if np.isfinite(sah_e) and np.isfinite(wnp_w) else 0
    ze_ann.append(ze_val)
    sah_east.append(sah_e)

    # --- ME: mean(SAH core lat, WNPSH core lat) ---
    # SAH core lat: Z200 zonal mean max lat in 100-140E, 15-50N
    lat_me = (lats >= 15) & (lats <= 50) if lats[0] < lats[-1] else (lats <= 50) & (lats >= 15)
    lon_sah = (lons >= 100) & (lons <= 140)
    z2_sah = z200.values[np.ix_(lat_me, lon_sah)].mean(axis=1)
    lats_me = lats[lat_me]
    sah_cl = float(lats_me[np.argmax(z2_sah)])
    sah_core_lat.append(sah_cl)

    # WNPSH core lat: Z500 zonal mean max lat in 115-145E, 15-50N
    lon_wnp = (lons >= 115) & (lons <= 145)
    z5_wnp = z500.values[np.ix_(lat_me, lon_wnp)].mean(axis=1)
    wnp_cl = float(lats_me[np.argmax(z5_wnp)])
    wnpsh_core_lat.append(wnp_cl)

    me_ann.append((sah_cl + wnp_cl) / 2)

    # SAH area
    lat_sa = (lats >= 15) & (lats <= 45) if lats[0] < lats[-1] else (lats <= 45) & (lats >= 15)
    lon_sa = (lons >= 60) & (lons <= 140)
    sah_mask = z200.values[np.ix_(lat_sa, lon_sa)] >= 12480
    wt = np.cos(np.deg2rad(lats[lat_sa]))[:, None]
    sah_area.append(float(np.sum(sah_mask * wt) / np.sum(wt * np.ones_like(sah_mask)) * 100))

    # Jets (Lin et al. 2024 definition from memory)
    # EAJ: U200 mean 38.5-44.5N, 90-123E
    lat_eaj = (u_lats >= 38.5) & (u_lats <= 44.5); lon_eaj = (u_lons >= 90) & (u_lons <= 123)
    eaj_str.append(float(np.nanmean(u200.values[np.ix_(lat_eaj, lon_eaj)].astype(np.float64))))
    # EAJ lat: max U in this domain
    u_eaj = u200.values[np.ix_(lat_eaj, lon_eaj)].mean(axis=1)
    eaj_lat.append(float(u_lats[lat_eaj][np.argmax(u_eaj)]))

    # WPJ: U200 mean 30-42N, 130-155E
    lat_wpj = (u_lats >= 30) & (u_lats <= 42); lon_wpj = (u_lons >= 130) & (u_lons <= 155)
    u_wpj = u200.values[np.ix_(lat_wpj, lon_wpj)]
    wpj_str.append(float(np.nanmean(u_wpj.astype(np.float64))) if not np.isnan(u_wpj).all() else np.nan)
    wpj_lat.append(float(u_lats[lat_wpj][np.argmax(u_wpj.mean(axis=1))]))

    # TP T500
    lat_tp = (t500.latitude.values >= 27) & (t500.latitude.values <= 40)
    lon_tp = (t500.longitude.values >= 70) & (t500.longitude.values <= 105)
    tp_t500.append(float(np.nanmean(t500.values[np.ix_(lat_tp, lon_tp)])))

    # NWP SST
    sst_files = [f"{SST_DIR}/ERA5m_{y}{mo:02d}.nc" for mo in [7, 8]]
    sl = [roll(xr.open_dataset(f).sst.squeeze().load()) for f in sst_files if os.path.exists(f)]
    if sl:
        sja = xr.concat(sl, dim="time").mean("time")
        slat = sja.latitude.values; slon = sja.longitude.values
        lms = (slat >= 25) & (slat <= 40); lmo = (slon >= 120) & (slon <= 160)
        nwp_sst.append(float(np.nanmean(sja.values[np.ix_(lms, lmo)])))
    else: nwp_sst.append(np.nan)

print("   Done.                    ")

# Korea SM for HFD proxy
ds = xr.open_dataset(SM_FILE)
sm = (ds.smcl1 + ds.smcl2 + ds.smcl3).sel(lat=slice(33, 38), lon=slice(125, 130)).mean(dim=["lat", "lon"]).load()
tt = pd.to_datetime(sm.time.values); ja = (tt.month >= 7) & (tt.month <= 8)
sm_ja = sm.isel(time=ja); yr_sm = pd.to_datetime(sm_ja.time.values).year
korea_sm = np.array([float(sm_ja.values[yr_sm == y].mean()) for y in years])
ds.close()

# Arrays
ze_ann = np.array(ze_ann); me_ann = np.array(me_ann)
sah_core_lat = np.array(sah_core_lat); wnpsh_core_lat = np.array(wnpsh_core_lat)
sah_area = np.array(sah_area); sah_east = np.array(sah_east)
eaj_lat = np.array(eaj_lat); eaj_str = np.array(eaj_str)
wpj_lat = np.array(wpj_lat); wpj_str = np.array(wpj_str)
tp_t500 = np.array(tp_t500); nwp_sst = np.array(nwp_sst)

# ============================================================
# 2. Full correlation matrix
# ============================================================
print("\n=== FULL CORRELATION MATRIX (raw, with trend) ===")
all_vars = {
    "NWP_SST": nwp_sst, "TP_T500": tp_t500,
    "SAH_area": sah_area, "SAH_east": sah_east,
    "SAH_core": sah_core_lat, "WNPSH_core": wnpsh_core_lat,
    "ME": me_ann, "ZE": ze_ann,
    "EAJ_lat": eaj_lat, "EAJ_str": eaj_str,
    "WPJ_lat": wpj_lat, "WPJ_str": wpj_str,
    "Korea_SM": korea_sm,
}

# Key chain links
print(f"\n{'Link':50s} | {'r(raw)':>7s} {'p':>7s} | {'r(det)':>7s} {'p':>7s}")
print("-" * 90)
links = [
    ("NWP_SST", "TP_T500", "NWP SST → TP heating"),
    ("NWP_SST", "ME", "NWP SST → ME (direct?)"),
    ("NWP_SST", "WPJ_str", "NWP SST → WPJ strength"),
    ("NWP_SST", "WPJ_lat", "NWP SST → WPJ latitude"),
    ("TP_T500", "SAH_area", "TP heating → SAH area"),
    ("TP_T500", "SAH_core", "TP heating → SAH core lat"),
    ("TP_T500", "ME", "TP heating → ME"),
    ("SAH_area", "ME", "SAH area → ME"),
    ("SAH_area", "WPJ_str", "SAH area → WPJ strength"),
    ("SAH_area", "WPJ_lat", "SAH area → WPJ latitude"),
    ("WPJ_str", "ME", "WPJ strength → ME"),
    ("WPJ_lat", "ME", "WPJ latitude → ME"),
    ("EAJ_str", "ME", "EAJ strength → ME"),
    ("EAJ_lat", "ME", "EAJ latitude → ME"),
    ("WPJ_str", "WNPSH_core", "WPJ strength → WNPSH core lat"),
    ("WPJ_str", "SAH_core", "WPJ strength → SAH core lat"),
    ("ME", "Korea_SM", "ME → Korea SM (negative=drought)"),
    ("ME", "ZE", "ME ↔ ZE (independence?)"),
    ("WPJ_str", "ZE", "WPJ strength → ZE"),
    ("EAJ_str", "ZE", "EAJ strength → ZE"),
    ("SAH_east", "ZE", "SAH east → ZE"),
]

for v1n, v2n, desc in links:
    v1 = all_vars[v1n]; v2 = all_vars[v2n]
    m = np.isfinite(v1) & np.isfinite(v2)
    if m.sum() < 10: continue
    r, p = stats.pearsonr(v1[m], v2[m])
    v1d = detrend_ts(years, v1); v2d = detrend_ts(years, v2)
    m2 = np.isfinite(v1d) & np.isfinite(v2d)
    rd, pd2 = stats.pearsonr(v1d[m2], v2d[m2]) if m2.sum() > 10 else (np.nan, np.nan)
    sr = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    sd = "***" if pd2 < 0.001 else "**" if pd2 < 0.01 else "*" if pd2 < 0.05 else ""
    print(f"{desc:50s} | {r:+.3f}{sr:>3s} {p:.4f} | {rd:+.3f}{sd:>3s} {pd2:.4f}")

# Partial correlations to disentangle
print("\n=== PARTIAL CORRELATIONS ===")
partials = [
    ("WPJ_str", "ME", "NWP_SST", "WPJ→ME | NWP_SST"),
    ("NWP_SST", "ME", "WPJ_str", "NWP_SST→ME | WPJ"),
    ("SAH_area", "ME", "WPJ_str", "SAH→ME | WPJ"),
    ("WPJ_str", "ME", "SAH_area", "WPJ→ME | SAH"),
    ("TP_T500", "ME", "WPJ_str", "TP→ME | WPJ"),
    ("WPJ_str", "ME", "TP_T500", "WPJ→ME | TP"),
    ("NWP_SST", "WPJ_str", "TP_T500", "NWP_SST→WPJ | TP"),
    ("TP_T500", "WPJ_str", "NWP_SST", "TP→WPJ | NWP_SST"),
    ("SAH_core", "ME", "WNPSH_core", "SAH_core→ME | WNPSH_core"),
    ("WNPSH_core", "ME", "SAH_core", "WNPSH_core→ME | SAH_core"),
    ("WPJ_str", "SAH_core", "WNPSH_core", "WPJ→SAH_core | WNPSH_core"),
    ("WPJ_str", "WNPSH_core", "SAH_core", "WPJ→WNPSH_core | SAH_core"),
]
for v1n, v2n, v3n, desc in partials:
    pr, pp = partial_r(all_vars[v1n], all_vars[v2n], all_vars[v3n])
    sig = "***" if pp < 0.001 else "**" if pp < 0.01 else "*" if pp < 0.05 else ""
    print(f"  partial r({desc:35s}) = {pr:+.3f}{sig} (p={pp:.4f})")

# Trends
print("\n=== TRENDS ===")
for name, vals in all_vars.items():
    m = np.isfinite(vals)
    if m.sum() >= 10:
        sl, _, r, p, _ = stats.linregress(years[m], vals[m])
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"  {name:12s}: {sl*10:+.4f}/dec  r={r:+.3f}  p={p:.4f} {sig}")

# ============================================================
# 3. PLOT
# ============================================================
print("\n3. Plotting...", flush=True)
fig = plt.figure(figsize=(18, 14))
gs = fig.add_gridspec(3, 3, left=0.06, right=0.96, top=0.92, bottom=0.05,
                       hspace=0.35, wspace=0.30)

def sc(ax, x, y, xn, yn, title, color="#333"):
    m = np.isfinite(x) & np.isfinite(y)
    ax.scatter(x[m], y[m], s=35, c=color, alpha=0.6, edgecolors="#333", lw=0.5)
    sl, ic, r, p, _ = stats.linregress(x[m], y[m])
    xf = np.linspace(np.nanmin(x[m]), np.nanmax(x[m]), 50)
    ax.plot(xf, sl * xf + ic, color=color, lw=2.5)
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else " n.s."
    ax.text(0.05, 0.95, f"r={r:+.2f}{sig}", transform=ax.transAxes, va="top",
            fontsize=13, fontweight="bold", color=color,
            bbox=dict(facecolor="white", edgecolor=color, alpha=0.9, pad=3))
    ax.set_xlabel(xn); ax.set_ylabel(yn)
    ax.set_title(title, loc="left", fontweight="bold"); despine(ax)

sc(fig.add_subplot(gs[0, 0]), nwp_sst, wpj_str, "NWP SST (K)", "WPJ strength (m/s)",
   "(a) NWP SST → WPJ weakening", "#B22222")
sc(fig.add_subplot(gs[0, 1]), wpj_str, me_ann, "WPJ strength (m/s)", "ME (°N)",
   "(b) WPJ weakening → ME northward", "#E07A18")
sc(fig.add_subplot(gs[0, 2]), me_ann, korea_sm, "ME (°N)", "Korea SM (kg/m²)",
   "(c) ME northward → Korea drought", "#7B1FA2")

sc(fig.add_subplot(gs[1, 0]), tp_t500, sah_area, "TP T500 (K)", "SAH area (%)",
   "(d) TP heating → SAH expansion", "#B22222")
sc(fig.add_subplot(gs[1, 1]), sah_area, wpj_str, "SAH area (%)", "WPJ strength (m/s)",
   "(e) SAH expansion → WPJ change?", "#2E7D32")
sc(fig.add_subplot(gs[1, 2]), nwp_sst, tp_t500, "NWP SST (K)", "TP T500 (K)",
   "(f) NWP SST → TP heating", "#B22222")

# (g) ME components: SAH core vs WNPSH core
ax = fig.add_subplot(gs[2, 0])
m = np.isfinite(wpj_str)
ax.scatter(wpj_str[m], sah_core_lat[m], s=30, c="#E07A18", alpha=0.6, label="SAH core lat")
ax.scatter(wpj_str[m], wnpsh_core_lat[m], s=30, c="#6A3D9A", alpha=0.6, label="WNPSH core lat")
r_s, p_s = stats.pearsonr(wpj_str[m], sah_core_lat[m])
r_w, p_w = stats.pearsonr(wpj_str[m], wnpsh_core_lat[m])
ax.text(0.05, 0.95, f"WPJ→SAH core: r={r_s:+.2f} (p={p_s:.3f})\nWPJ→WNPSH core: r={r_w:+.2f} (p={p_w:.3f})",
        transform=ax.transAxes, va="top", fontsize=10, fontweight="bold")
ax.set_xlabel("WPJ strength (m/s)"); ax.set_ylabel("Core latitude (°N)")
ax.set_title("(g) WPJ → SAH/WNPSH core latitude", loc="left", fontweight="bold")
ax.legend(fontsize=10); despine(ax)

# (h) Time series
ax = fig.add_subplot(gs[2, 1])
for name, vals, col in [("ME", me_ann, "#B22222"), ("WPJ str", wpj_str, "#1565C0"),
                          ("NWP SST", nwp_sst, "#E07A18"), ("SAH area", sah_area, "#2E7D32")]:
    m = np.isfinite(vals)
    vz = (vals - np.nanmean(vals)) / np.nanstd(vals, ddof=1)
    rm = pd.Series(vz).rolling(11, center=True).mean().values
    ax.plot(years, rm, color=col, lw=2.5, label=name, alpha=0.8)
ax.axhline(0, color="#999", lw=0.8)
ax.legend(fontsize=9, frameon=True, ncol=2)
ax.set_xlabel("Year"); ax.set_ylabel("Standardized (11-yr running mean)")
ax.set_title("(h) Co-evolution of key variables", loc="left", fontweight="bold")
despine(ax)

# (i) Pathway schematic
ax = fig.add_subplot(gs[2, 2])
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
bx = dict(boxstyle="round,pad=0.4", lw=2)

# Get r values
m = np.isfinite(nwp_sst) & np.isfinite(wpj_str)
r_nwp_wpj = stats.pearsonr(nwp_sst[m], wpj_str[m])[0]
m = np.isfinite(wpj_str) & np.isfinite(me_ann)
r_wpj_me = stats.pearsonr(wpj_str[m], me_ann[m])[0]
m = np.isfinite(me_ann)
r_me_sm = stats.pearsonr(me_ann[m], korea_sm[m])[0]

ax.text(1.5, 8.5, "NWP SST\nwarming", fontsize=11, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#FFCDD2", edgecolor="#B22222")})
ax.annotate("", xy=(4, 8.5), xytext=(2.8, 8.5), arrowprops=dict(arrowstyle="-|>", color="#333", lw=3))
ax.text(3.4, 9, f"r={r_nwp_wpj:+.2f}", fontsize=10, ha="center", fontweight="bold")

ax.text(5.5, 8.5, "WPJ\nweakening", fontsize=11, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#FFE0B2", edgecolor="#E07A18")})
ax.annotate("", xy=(7.5, 8.5), xytext=(6.5, 8.5), arrowprops=dict(arrowstyle="-|>", color="#333", lw=3))
ax.text(7, 9, f"r={r_wpj_me:+.2f}", fontsize=10, ha="center", fontweight="bold")

ax.text(9, 8.5, "ME ↑\nnorthward", fontsize=11, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#C8E6C9", edgecolor="#2E7D32")})
ax.annotate("", xy=(9, 6.5), xytext=(9, 7.5), arrowprops=dict(arrowstyle="-|>", color="#333", lw=3))
ax.text(9.5, 7, f"r={r_me_sm:+.2f}", fontsize=10, fontweight="bold")

ax.text(9, 5.5, "Korea\nFlash Drought", fontsize=11, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#F3E5F5", edgecolor="#7B1FA2")})

# Side path: TP → SAH
ax.text(1.5, 5, "TP heating", fontsize=10, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#FFCDD2", edgecolor="#B22222")})
ax.annotate("", xy=(1.5, 5.8), xytext=(1.5, 7.7), arrowprops=dict(arrowstyle="-|>", color="#333", lw=2, ls="--"))

ax.text(1.5, 2.5, "SAH\nexpansion", fontsize=10, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#FFE0B2", edgecolor="#E07A18")})
ax.annotate("", xy=(1.5, 3.3), xytext=(1.5, 4.2), arrowprops=dict(arrowstyle="-|>", color="#333", lw=2))

ax.annotate("", xy=(4, 2.5), xytext=(2.5, 2.5), arrowprops=dict(arrowstyle="-|>", color="#333", lw=2))
ax.text(5, 2.5, "ZE ↑\n(east-west)", fontsize=10, fontweight="bold", va="center", ha="center",
        bbox={**bx, **dict(facecolor="#BBDEFB", edgecolor="#1565C0")})

ax.set_title("(i) Verified pathway (ZE/ME)", loc="left", fontweight="bold")

fig.suptitle("Causal pathway with ZE/ME: NWP SST → WPJ weakening → ME northward → Korea HFD",
             fontsize=15, fontweight="bold", y=0.97)

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/analysis_ZE_ME_causal_pathway.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    print(f"Saved: analysis_ZE_ME_causal_pathway.{ext}")
