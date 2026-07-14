#!/usr/bin/env python3
"""Q1: best SST precursor for each pathway. Sweep season (prevDJF, MAM, JJA-conc)
x region, detrended, with LOYO for the top candidate. Decide Fig4 predictors."""
import os
os.environ["OMP_NUM_THREADS"] = "2"; os.environ["MKL_NUM_THREADS"] = "2"
import numpy as np, pandas as pd, xarray as xr
from scipy import stats
G = 9.80665; Y0, Y1 = 1982, 2023; YEARS = np.arange(Y0, Y1 + 1); N = len(YEARS)
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
SST = "/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature"
xstd = YEARS - YEARS.mean()
def dt(a): return a - np.polyval(np.polyfit(xstd, a, 1), xstd)
def stdz(a): d = dt(a); return (d - d.mean()) / d.std()
def loyo(x, y):
    x, y = dt(x), dt(y); n = len(x); pr = np.full(n, np.nan)
    for i in range(n):
        idx = np.delete(np.arange(n), i); s, b, *_ = stats.linregress(x[idx], y[idx]); pr[i] = s * x[i] + b
    return stats.pearsonr(pr, y)

# indices
z2 = []
for y in YEARS:
    ds = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    z2.append((ds["z"].sel(level=200, latitude=slice(80, 0), time=slice(f"{y}-07-01", f"{y}-08-31")).mean("time") / G).values)
    lat = ds["z"].sel(latitude=slice(80, 0)).latitude.values; lon = ds["longitude"].values; ds.close()
z2 = np.array(z2); lon2 = np.where(lon > 180, lon - 360, lon); o = np.argsort(lon2); lon = lon2[o]; z2 = z2[:, :, o]
def bx(f, a, b, c, d):
    la = (lat >= a) & (lat <= b); lo = (lon >= c) & (lon <= d); w = np.cos(np.deg2rad(lat[la]))[:, None]
    return (f[:, la][:, :, lo] * w[None]).sum((1, 2)) / (w.sum() * lo.sum())
kj = stdz(bx(z2, 35, 50, 120, 145)); ea = stdz(bx(z2, 30, 40, 100, 120))

def sst_season(months, yroff):  # months e.g.[12,1,2]; yroff applies to months>=12
    arr = []
    for y in YEARS:
        mm = []
        for m in months:
            yy = y + (yroff if m >= 12 else 0)
            f = f"{SST}/ERA5m_{yy}{m:02d}.nc"
            mm.append(xr.open_dataset(f)["sst"].isel(time=0).values if os.path.exists(f) else np.full((181, 360), np.nan))
        arr.append(np.nanmean(mm, 0))
    d0 = xr.open_dataset(f"{SST}/ERA5m_200007.nc"); la = d0.latitude.values; lo = d0.longitude.values; d0.close()
    a = np.array(arr); lo2 = np.where(lo > 180, lo - 360, lo); oo = np.argsort(lo2)
    return a[:, :, oo], la, lo2[oo]
seasons = {"prevDJF": ([12, 1, 2], -1), "MAM": ([3, 4, 5], 0), "JJA": ([6, 7, 8], 0)}
SSTs = {k: sst_season(v[0], v[1]) for k, v in seasons.items()}

REG = {"Phil/WNP (5-20N,120-150E)": (5, 20, 120, 150),
       "SCS (5-20N,105-120E)": (5, 20, 105, 120),
       "MaritimeCont (10S-5N,100-140E)": (-10, 5, 100, 140),
       "BoB/Indian (8-22N,75-100E)": (8, 22, 75, 100),
       "TropIndianO (10S-10N,50-95E)": (-10, 10, 50, 95),
       "Nino3.4 (5S-5N,190-240E)": (-5, 5, -170, -120),
       "KJ-marginal (28-42N,120-145E)": (28, 42, 120, 145)}
def sbx(S, la, lo, a, b, c, d):
    laa = (la >= a) & (la <= b); loo = (lo >= c) & (lo <= d)
    return np.nanmean(S[:, laa][:, :, loo], (1, 2))

for name, idx in [("PATHWAY-1  Korea-Japan (Z200_KJ)", kj), ("PATHWAY-2  SE-China (Z200_EA)", ea)]:
    print(f"\n================ {name} ================")
    print(f"  {'region':32s} {'prevDJF':>9s} {'MAM':>9s} {'JJA':>9s}")
    best = (0, None, None)
    for rn, (a, b, c, d) in REG.items():
        row = []
        for sk in ("prevDJF", "MAM", "JJA"):
            S, la, lo = SSTs[sk]; r, p = stats.pearsonr(idx, dt(sbx(S, la, lo, a, b, c, d)))
            row.append(f"{r:+.2f}{'*' if p<0.05 else ' '}")
            if p < 0.05 and abs(r) > abs(best[0]) and sk != "JJA":  # lead-only for predictor
                best = (r, rn, sk)
        print(f"  {rn:32s} {row[0]:>9s} {row[1]:>9s} {row[2]:>9s}")
    if best[1]:
        S, la, lo = SSTs[best[2]]; a, b, c, d = REG[best[1]]
        rl, pl = loyo(sbx(S, la, lo, a, b, c, d), idx)
        print(f"  >>> BEST LEAD predictor: {best[1]} [{best[2]}] r={best[0]:+.2f}  LOYO={rl:+.2f}(p={pl:.3f})")
