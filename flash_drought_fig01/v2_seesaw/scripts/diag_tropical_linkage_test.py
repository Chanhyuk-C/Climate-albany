#!/usr/bin/env python3
"""Test tropical linkage of BOTH pathways (KJ high, EA/SE-China high):
convection (OLR, precip) and SST, JA-simultaneous and spring-lead.
Answers: (1) does Korea-Japan ALSO have a tropical link? (2) OLR vs SST - which
diagnostic best shows each pathway's tropical origin?"""
import os
os.environ["OMP_NUM_THREADS"] = "2"; os.environ["MKL_NUM_THREADS"] = "2"
import numpy as np, pandas as pd, xarray as xr
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs, cartopy.feature as cfeature
from matplotlib.patches import Rectangle
import warnings; warnings.filterwarnings("ignore")

Y0, Y1 = 1982, 2023; YEARS = np.arange(Y0, Y1 + 1); N = len(YEARS); G = 9.80665
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
SL = "/data1/ERA5/single_level/monthly_1.0"
OUTD = ("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/"
        "004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY/v2_seesaw/diagnostics")
KJ_BOX = (35, 50, 120, 145); EA_BOX = (30, 40, 100, 120)
xstd = YEARS - YEARS.mean()
def dt(a):
    if a.ndim == 1: return a - np.polyval(np.polyfit(xstd, a, 1), xstd)
    b = np.polyfit(xstd, a.reshape(N, -1), 1); return a - (np.outer(xstd, b[0]) + b[1]).reshape(a.shape)
def stdz(a): d = dt(a); return (d - d.mean()) / d.std()

# ---- indices from JA Z200 ----
print("indices...", flush=True)
z2 = []
for y in YEARS:
    ds = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    z2.append((ds["z"].sel(level=200, latitude=slice(80, 0),
               time=slice(f"{y}-07-01", f"{y}-08-31")).mean("time") / G).values)
    lats = ds["z"].sel(latitude=slice(80, 0)).latitude.values; lons = ds["longitude"].values
    ds.close()
z2 = np.array(z2)
lonr = np.where(lons > 180, lons - 360, lons); od = np.argsort(lonr); lons = lonr[od]; z2 = z2[:, :, od]
def boxidx(f, b):
    la = (lats >= b[0]) & (lats <= b[1]); lo = (lons >= b[2]) & (lons <= b[3])
    w = np.cos(np.deg2rad(lats[la]))[:, None]
    return (f[:, la][:, :, lo] * w[None]).sum((1, 2)) / (w.sum() * lo.sum())
kj_s = stdz(boxidx(z2, KJ_BOX)); ea_s = stdz(boxidx(z2, EA_BOX))

# ---- monthly-field loader: seasonal mean per year ----
def load_season(var, folder, months, yr_offset=0):
    """mean over given months (list); yr_offset=-1 uses Dec of prev year etc."""
    arr = []
    for y in YEARS:
        mm = []
        for m in months:
            yy = y + (yr_offset if m >= 12 else 0)
            f = f"{SL}/{folder}/ERA5m_{yy}{m:02d}.nc"
            if not os.path.exists(f): mm = None; break
            d = xr.open_dataset(f); mm.append(d[var].isel(time=0).values);
            la_ = d.latitude.values; lo_ = d.longitude.values; d.close()
        arr.append(np.nanmean(mm, 0) if mm is not None else np.full((181, 360), np.nan))
    a = np.array(arr)
    lor = np.where(lo_ > 180, lo_ - 360, lo_); o = np.argsort(lor)
    return a[:, :, o], la_, lor[o]

print("loading OLR/precip/SST ...", flush=True)
olr, latm, lonm = load_season("mtnlwrf", "mean_top_net_long_wave_radiation_flux", [7, 8])
pr,  _, _       = load_season("tp", "total_precipitation", [7, 8])
sstJA, _, _     = load_season("sst", "sea_surface_temperature", [7, 8])
sstMAM, _, _    = load_season("sst", "sea_surface_temperature", [3, 4, 5])

def regmap(field, idx_s):
    fd = dt(field); reg = (fd * idx_s[:, None, None]).mean(0)
    sd = fd.std(0); sd[sd == 0] = np.nan
    rr = reg / sd; t = rr * np.sqrt((N - 2) / (1 - rr**2)); p = 2 * stats.t.sf(np.abs(t), N - 2)
    return reg, p, rr

def boxmean(field, box, la, lo):
    laa = (la >= box[0]) & (la <= box[1]); loo = (lo >= box[2]) & (lo <= box[3])
    return np.nanmean(field[:, laa][:, :, loo], (1, 2))

# tropical diagnostic boxes
TBOX = {"WNP/Phil (5-20N,120-150E)": (5, 20, 120, 150),
        "SCS (5-20N,105-120E)":      (5, 20, 105, 120),
        "BoB/Indian (8-22N,75-100E)": (8, 22, 75, 100),
        "MaritimeCont (10S-5N,100-140E)": (-10, 5, 100, 140)}

print("\n================ TROPICAL LINKAGE TEST ================")
for name, idx in [("Pathway1 KJ", kj_s), ("Pathway2 EA", ea_s)]:
    print(f"\n--- {name} ---")
    for bn, bx in TBOX.items():
        o = boxmean(olr, bx, latm, lonm); p_ = boxmean(pr, bx, latm, lonm)
        ro, po = stats.pearsonr(idx, dt(o)); rp, pp = stats.pearsonr(idx, dt(p_))
        so = boxmean(sstJA, bx, latm, lonm); sm = boxmean(sstMAM, bx, latm, lonm)
        rso, pso = stats.pearsonr(idx, dt(so)); rsm, psm = stats.pearsonr(idx, dt(sm))
        sig = lambda p: "*" if p < 0.05 else " "
        print(f"  {bn:32s} OLR r={ro:+.2f}{sig(po)} precip r={rp:+.2f}{sig(pp)} "
              f"| SST_JA r={rso:+.2f}{sig(pso)} SST_MAM r={rsm:+.2f}{sig(psm)}")

# ---- comparison figure: OLR(JA) and SST(MAM) regressions for both pathways ----
proj = ccrs.PlateCarree()
LO, LA = np.meshgrid(lonm, latm)
fig, axs = plt.subplots(2, 2, figsize=(14, 7), subplot_kw={"projection": proj})
def panel(ax, reg, p, title, lv, cmap, unit):
    ax.set_extent([40, 180, -15, 60], crs=proj)
    ax.coastlines(lw=0.4, color="0.4")
    cf = ax.contourf(LO, LA, reg, levels=lv, cmap=cmap, extend="both", transform=proj)
    ax.scatter(LO[p < 0.05], LA[p < 0.05], s=0.4, c="k", alpha=0.3, transform=proj)
    for bn, bx in TBOX.items():
        ax.add_patch(Rectangle((bx[2], bx[0]), bx[3]-bx[2], bx[1]-bx[0], fill=False,
                     ec="k", lw=0.7, ls=":", transform=proj))
    gl = ax.gridlines(draw_labels=True, lw=0.2, color="0.9"); gl.top_labels = gl.right_labels = False
    gl.xlabel_style = {"size": 7}; gl.ylabel_style = {"size": 7}
    ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left")
    plt.colorbar(cf, ax=ax, shrink=0.7, pad=0.02, label=unit)
ro_kj, po_kj, _ = regmap(olr, kj_s); ro_ea, po_ea, _ = regmap(olr, ea_s)
rs_kj, ps_kj, _ = regmap(sstMAM, kj_s); rs_ea, ps_ea, _ = regmap(sstMAM, ea_s)
lvo = np.linspace(-8, 8, 13); lvs = np.linspace(-0.4, 0.4, 13)
panel(axs[0, 0], ro_kj, po_kj, "(a) JA OLR on KJ (P1)  [blue=more convection]", lvo, "RdBu_r", "W/m² per σ")
panel(axs[0, 1], ro_ea, po_ea, "(b) JA OLR on EA (P2)", lvo, "RdBu_r", "W/m² per σ")
panel(axs[1, 0], rs_kj, ps_kj, "(c) MAM SST on KJ (P1)", lvs, "RdBu_r", "K per σ")
panel(axs[1, 1], rs_ea, ps_ea, "(d) MAM SST on EA (P2)", lvs, "RdBu_r", "K per σ")
fig.suptitle("Tropical linkage of the two pathways: convection (OLR) & spring SST  (JA 1982-2023)",
             fontsize=12.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
out = f"{OUTD}/diag_tropical_linkage_test.png"
plt.savefig(out, dpi=160, bbox_inches="tight"); print("\nSAVED", out, flush=True)
