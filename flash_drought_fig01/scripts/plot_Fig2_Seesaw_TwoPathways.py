#!/usr/bin/env python3
"""FIGURE 2 (publication) - Subtropical-high SEESAW & two flash-drought pathways
of distinct remote origin. Uses paper style module (fig_style_refined)."""
import os, sys
os.environ["OMP_NUM_THREADS"] = "2"; os.environ["MKL_NUM_THREADS"] = "2"
import numpy as np, pandas as pd, xarray as xr
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs, cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from matplotlib.patches import Rectangle
import warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_style_refined import apply_style, PROJ, C_P1, C_P2, CMAP_DIV, sig_stars
apply_style()

G = 9.80665; a_earth = 6.371e6; OMEGA = 7.292e-5
Y0, Y1 = 1982, 2023; YEARS = np.arange(Y0, Y1 + 1); N = len(YEARS)
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
SL = "/data1/ERA5/single_level/monthly_1.0"
HFD_NC = ("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/"
          "002.Percentile/004.Qing_relax/HFD_ERA5-land_RootSM_19822023.nc")
OUTD = ("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/"
        "004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY")
KJ_BOX = (35, 50, 120, 145); EA_BOX = (30, 40, 100, 120)
WNPSH_BOX = (15, 25, 115, 150); PJ_S = (10, 20, 120, 150); PJ_N = (30, 40, 130, 160)
KJ_HFD_BOX = (33, 45, 126, 146); SEC_HFD_BOX = (20, 35, 95, 122)
xstd = YEARS - YEARS.mean()
def dt(a):
    if a.ndim == 1: return a - np.polyval(np.polyfit(xstd, a, 1), xstd)
    b = np.polyfit(xstd, a.reshape(N, -1), 1); return a - (np.outer(xstd, b[0]) + b[1]).reshape(a.shape)
def stdz(a): d = dt(a); return (d - d.mean()) / d.std()
def pcorr(a, b, c):
    a, b, c = dt(a), dt(b), dt(c)
    ra = a - np.polyval(np.polyfit(c, a, 1), c); rb = b - np.polyval(np.polyfit(c, b, 1), c)
    return stats.pearsonr(ra, rb)
def compute_waf(psi, u, v, lats, lons, p):
    if lats[0] > lats[-1]:
        psi, u, v, latsA, fl = psi[::-1], u[::-1], v[::-1], lats[::-1], True
    else: latsA, fl = lats, False
    ny, nx = psi.shape; lr = np.deg2rad(latsA); nr = np.deg2rad(lons)
    cl = np.maximum(np.cos(lr)[:, None] * np.ones((ny, nx)), 0.1)
    dy = np.gradient(lr) * a_earth; dx = np.gradient(nr) * a_earth * cl
    px = np.gradient(psi, axis=1) / dx; py = np.gradient(psi, axis=0) / dy[:, None]
    pxx = np.gradient(px, axis=1) / dx; pyy = np.gradient(py, axis=0) / dy[:, None]
    pxy = np.gradient(px, axis=0) / dy[:, None]
    sp = np.sqrt(u**2 + v**2) + 1e-10; pc = (p / 1000.) * cl / (2 * sp)
    Fx = pc * (u * (px**2 - psi * pxx) + v * (px * py - psi * pxy))
    Fy = pc * (u * (px * py - psi * pxy) + v * (py**2 - psi * pyy))
    if fl: Fx, Fy = Fx[::-1], Fy[::-1]
    Fx = np.where(np.isfinite(Fx), Fx, 0); Fy = np.where(np.isfinite(Fy), Fy, 0)
    m = np.sqrt(Fx**2 + Fy**2); vm = m[m > 0]
    if len(vm):
        cap = np.nanpercentile(vm, 99); Fx = np.where(m > cap, Fx * cap / m, Fx); Fy = np.where(m > cap, Fy * cap / m, Fy)
    return Fx, Fy
def z_to_psi(z, lats):
    f = 2 * OMEGA * np.sin(np.deg2rad(lats))[:, None]; f = np.where(np.abs(f) < 1e-6, np.sign(f) * 1e-6, f)
    return np.where(np.isfinite(G * z / f), G * z / f, 0)

print("loading fields ...", flush=True)
z2, z5, z8, u2, v2 = [], [], [], [], []
for y in YEARS:
    ds = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    s = dict(latitude=slice(80, 0), time=slice(f"{y}-07-01", f"{y}-08-31"))
    z2.append((ds["z"].sel(level=200, **s).mean("time") / G).values)
    z5.append((ds["z"].sel(level=500, **s).mean("time") / G).values)
    z8.append((ds["z"].sel(level=850, **s).mean("time") / G).values)
    u2.append(ds["u"].sel(level=200, **s).mean("time").values)
    v2.append(ds["v"].sel(level=200, **s).mean("time").values)
    lats = ds["z"].sel(latitude=slice(80, 0)).latitude.values; lons = ds["longitude"].values
    ds.close()
z2, z5, z8, u2, v2 = map(np.array, (z2, z5, z8, u2, v2))
lonr = np.where(lons > 180, lons - 360, lons); od = np.argsort(lonr); lons = lonr[od]
z2, z5, z8, u2, v2 = [a[:, :, od] for a in (z2, z5, z8, u2, v2)]
def load_olr():
    arr = []
    for y in YEARS:
        m = [xr.open_dataset(f"{SL}/mean_top_net_long_wave_radiation_flux/ERA5m_{y}{mm:02d}.nc")["mtnlwrf"].isel(time=0).values for mm in (7, 8)]
        arr.append(np.nanmean(m, 0))
    d0 = xr.open_dataset(f"{SL}/mean_top_net_long_wave_radiation_flux/ERA5m_200007.nc")
    la = d0.latitude.values; lo = d0.longitude.values; d0.close()
    a = np.array(arr); lor = np.where(lo > 180, lo - 360, lo); o = np.argsort(lor)
    return a[:, :, o], la, lor[o]
olr, olat, olon = load_olr()

def boxidx(f, b, la=lats, lo=lons):
    laa = (la >= b[0]) & (la <= b[1]); loo = (lo >= b[2]) & (lo <= b[3])
    w = np.cos(np.deg2rad(la[laa]))[:, None]
    return (f[:, laa][:, :, loo] * w[None]).sum((1, 2)) / (w.sum() * loo.sum())
kj_s = stdz(boxidx(z2, KJ_BOX)); ea_s = stdz(boxidx(z2, EA_BOX))
kj_raw = boxidx(z2, KJ_BOX); ea_raw = boxidx(z2, EA_BOX)
wnpsh = boxidx(z5, WNPSH_BOX); pj = boxidx(z8, PJ_S) - boxidx(z8, PJ_N)
def regmap(field, idx):
    fd = dt(field); reg = (fd * idx[:, None, None]).mean(0); sd = fd.std(0); sd[sd == 0] = np.nan
    rr = reg / sd; t = rr * np.sqrt((N - 2) / (1 - rr**2)); return reg, 2 * stats.t.sf(np.abs(t), N - 2)
reg_kj2, _ = regmap(z2, kj_s)
Fx, Fy = compute_waf(z_to_psi(reg_kj2, lats), u2.mean(0), v2.mean(0), lats, lons, 200.)
z5_kj, p5_kj = regmap(z5, kj_s); z5_ea, p5_ea = regmap(z5, ea_s)
olr_ea, polr_ea = regmap(olr, ea_s); z2_ea, _ = regmap(z2, ea_s)
h = xr.open_dataset(HFD_NC); tt = pd.to_datetime(h.time.values); jaM = np.isin(tt.month, [7, 8])
freq = h["frequency"].isel(time=jaM); yrs_t = tt[jaM].year
def hfd_region(b):
    la = (h.lat >= b[0]) & (h.lat <= b[1]); lo = (h.lon >= b[2]) & (h.lon <= b[3])
    sub = freq.sel(lat=h.lat[la], lon=h.lon[lo]).mean(("lat", "lon"), skipna=True).values
    return np.array([sub[yrs_t == y].sum() for y in YEARS])
hfd_kj = hfd_region(KJ_HFD_BOX); hfd_sec = hfd_region(SEC_HFD_BOX); h.close()
pw_kj = pcorr(wnpsh, kj_raw, ea_raw); pw_ea = pcorr(wnpsh, ea_raw, kj_raw)
pj_kj = pcorr(pj, kj_raw, ea_raw); pj_ea = pcorr(pj, ea_raw, kj_raw)
own_kj = pcorr(kj_raw, hfd_kj, ea_raw); own_ea = pcorr(ea_raw, hfd_sec, kj_raw)
crs_kj = pcorr(kj_raw, hfd_sec, ea_raw); crs_ea = pcorr(ea_raw, hfd_kj, kj_raw)

# ================= FIGURE =================
LO2, LA2 = np.meshgrid(lons, lats); LOo, LAo = np.meshgrid(olon, olat)
fig = plt.figure(figsize=(180/25.4, 200/25.4))
gs = gridspec.GridSpec(4, 2, height_ratios=[1.0, 0.62, 0.82, 0.58], hspace=0.46, wspace=0.13,
                       top=0.955, bottom=0.05, left=0.055, right=0.9)
def basemap(ax, ext, xt, yt):
    ax.set_extent(ext, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#F2F1ED", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="white", zorder=0)
    ax.coastlines("110m", linewidth=0.45, color="#333333", zorder=4)
    ax.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=0.22, edgecolor="#888888", zorder=4)
    ax.set_xticks(xt, crs=PROJ); ax.set_yticks(yt, crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=6.5, length=2.5, width=0.6)
def box(ax, b, c, ls="-", lw=1.4):
    ax.add_patch(Rectangle((b[2], b[0]), b[3]-b[2], b[1]-b[0], fill=False, ec=c, lw=lw, ls=ls, transform=PROJ, zorder=8))
def cb(cf, ax, label, tick=None):
    c = plt.colorbar(cf, ax=ax, orientation="vertical", fraction=0.022, pad=0.015, extend="both")
    c.set_label(label, fontsize=7); c.ax.tick_params(labelsize=6.2)
    if tick is not None: c.set_ticks(tick)
    return c
def plab(ax, s):
    ax.set_title(s, fontsize=8.5, fontweight="bold", loc="left", pad=3)

XT1 = [80, 100, 120, 140, 160]; YT1 = [10, 20, 30, 40, 50]
lv5 = np.linspace(-15, 15, 11); lv2 = np.linspace(-24, 24, 13); lvo = np.linspace(-6, 6, 13)

# Row1: seesaw
axa = fig.add_subplot(gs[0, 0], projection=PROJ); basemap(axa, [70, 173, 6, 57], XT1, YT1)
cf = axa.contourf(LO2, LA2, z5_kj, levels=lv5, cmap=CMAP_DIV, extend="both", transform=PROJ, zorder=1)
axa.scatter(LO2[p5_kj < 0.05], LA2[p5_kj < 0.05], s=0.35, c="#333", alpha=0.28, transform=PROJ, zorder=5)
box(axa, KJ_BOX, C_P1); box(axa, WNPSH_BOX, "#1B7A1B", "--")
axa.text(121, 51.5, "high shifts NE", color=C_P1, fontsize=7, fontweight="bold", transform=PROJ, zorder=9)
plab(axa, "(a) Seesaw phase 1 → Korea–Japan")
axb = fig.add_subplot(gs[0, 1], projection=PROJ); basemap(axb, [70, 173, 6, 57], XT1, YT1)
cfb = axb.contourf(LO2, LA2, z5_ea, levels=lv5, cmap=CMAP_DIV, extend="both", transform=PROJ, zorder=1)
axb.scatter(LO2[p5_ea < 0.05], LA2[p5_ea < 0.05], s=0.35, c="#333", alpha=0.28, transform=PROJ, zorder=5)
box(axb, EA_BOX, C_P2); box(axb, WNPSH_BOX, "#1B7A1B", "--")
axb.text(100, 42.5, "high sits SW", color=C_P2, fontsize=7, fontweight="bold", transform=PROJ, zorder=9)
plab(axb, "(b) Seesaw phase 2 → SE-China")
_c = fig.colorbar(cfb, ax=[axa, axb], orientation="vertical", fraction=0.020, pad=0.02, extend="both")
_c.set_label("Z500 (m σ⁻¹)", fontsize=7); _c.set_ticks([-15, 0, 15]); _c.ax.tick_params(labelsize=6.2)

# Row2: P1 origin (full width)
axc = fig.add_subplot(gs[1, :], projection=PROJ); basemap(axc, [-120, 176, 6, 73], [-120, -60, 0, 60, 120, 180], [20, 40, 60])
cf2 = axc.contourf(LO2, LA2, reg_kj2, levels=lv2, cmap=CMAP_DIV, extend="both", transform=PROJ, zorder=1)
axc.contour(LO2, LA2, u2.mean(0), levels=[25, 35], colors="#1B7A1B", linewidths=0.55, transform=PROJ, zorder=3)
st = 5
q = axc.quiver(LO2[::st, ::st], LA2[::st, ::st], Fx[::st, ::st], Fy[::st, ::st], scale=7, width=0.0016,
               color="#111", transform=PROJ, zorder=6)
axc.quiverkey(q, 0.945, 1.06, 0.5, "WAF 0.5 m²s⁻²", labelpos="E", fontproperties={"size": 6}, coordinates="axes")
box(axc, KJ_BOX, C_P1)
plab(axc, "(c) Pathway-1 origin — mid-latitude Eurasian jet wave train")
cb(cf2, axc, "Z200 (m σ⁻¹)", [-24, 0, 24])

# Row3: P2 origin (full width)
axd = fig.add_subplot(gs[2, :], projection=PROJ); basemap(axd, [40, 176, -12, 54], [60, 90, 120, 150], [0, 20, 40])
cfo = axd.contourf(LOo, LAo, olr_ea, levels=lvo, cmap="BrBG_r", extend="both", transform=PROJ, zorder=1)
axd.scatter(LOo[polr_ea < 0.05], LAo[polr_ea < 0.05], s=0.35, c="#333", alpha=0.3, transform=PROJ, zorder=5)
axd.contour(LO2, LA2, z2_ea, levels=[6, 12, 18], colors="#111", linewidths=0.7, transform=PROJ, zorder=3)
box(axd, EA_BOX, C_P2)
axd.text(70, 4, "monsoon convection", color="#0f5b5b", fontsize=7, fontweight="bold", transform=PROJ, zorder=9)
plab(axd, "(d) Pathway-2 origin — tropical monsoon convection")
cb(cfo, axd, "OLR (W m⁻² σ⁻¹)", [-6, 0, 6])

# Row4: proof bars
def barpanel(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(top=False, right=False, direction="out", labelsize=7)
    ax.axhline(0, color="k", lw=0.7)
axe = fig.add_subplot(gs[3, 0]); barpanel(axe)
x = np.arange(2); wb = 0.36
b1 = axe.bar(x - wb/2, [pw_kj[0], pj_kj[0]], wb, color=C_P1, label="Korea–Japan", edgecolor="k", lw=0.4)
b2 = axe.bar(x + wb/2, [pw_ea[0], pj_ea[0]], wb, color=C_P2, label="SE-China", edgecolor="k", lw=0.4)
for bars, ps in [(b1, [pw_kj[1], pj_kj[1]]), (b2, [pw_ea[1], pj_ea[1]])]:
    for bb, pv in zip(bars, ps):
        yy = bb.get_height(); axe.text(bb.get_x()+bb.get_width()/2, yy+(0.015 if yy >= 0 else -0.05), sig_stars(pv), ha="center", fontsize=8, fontweight="bold")
axe.set_xticks(x); axe.set_xticklabels(["WNPSH core", "PJ pattern"], fontsize=7)
axe.set_ylabel("partial r", fontsize=7.5); axe.set_ylim(-0.58, 0.58); axe.legend(fontsize=6.5, loc="lower right")
plab(axe, "(e) Seesaw (partial r)")
axf = fig.add_subplot(gs[3, 1]); barpanel(axf)
names = ["KJ HFD\n~KJ|EA", "SEC HFD\n~EA|KJ", "KJ$_z$\n~SEC|EA", "EA$_z$\n~KJ|KJ"]
vals = [own_kj[0], own_ea[0], crs_kj[0], crs_ea[0]]; pvs = [own_kj[1], own_ea[1], crs_kj[1], crs_ea[1]]
cols = [C_P1, C_P2, "#9e9e9e", "#9e9e9e"]
bb = axf.bar(names, vals, color=cols, edgecolor="k", lw=0.4)
for r, pv in zip(bb, pvs):
    yy = r.get_height(); axf.text(r.get_x()+r.get_width()/2, yy+(0.02 if yy >= 0 else -0.07), sig_stars(pv), ha="center", fontsize=8, fontweight="bold")
axf.set_ylabel("partial r", fontsize=7.5); axf.set_ylim(-0.55, 0.88); axf.tick_params(labelsize=6.5)
plab(axf, "(f) Independent impact (partial r)")

fig.suptitle("Figure 2.  Subtropical-high seesaw drives two flash-drought pathways of distinct remote origin  (July–August 1982–2023)",
             fontsize=9.5, fontweight="bold", y=0.995)
for ext in ("png", "pdf"):
    plt.savefig(f"{OUTD}/Fig2_Seesaw_TwoPathways.{ext}")
print("SAVED Fig2_Seesaw_TwoPathways.png/pdf", flush=True)
