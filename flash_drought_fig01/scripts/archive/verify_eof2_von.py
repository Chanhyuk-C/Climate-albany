#!/usr/bin/env python3
"""Verify EOF2-VON causal relationship.
Check 1: Use only TRUE onset (first pentad of each VON episode) vs all pentads
Check 2: Null test with random pentads
Check 3: Bootstrap CI
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fig_style_refined import apply_style, despine
import warnings; warnings.filterwarnings("ignore")

apply_style()
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15,
                     "xtick.labelsize": 14, "ytick.labelsize": 14})

BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
OUTD = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
QUALITY_OUT = OUTD + "/FINAL_QUALITY"


def composite_eof2(von_idx, eof2_proj, nt, lags):
    means = []
    for lag in lags:
        targets = [idx + lag for idx in von_idx if 0 <= idx + lag < nt]
        vals = eof2_proj[targets]
        vals = vals[np.isfinite(vals)]
        means.append(np.mean(vals) if len(vals) > 0 else np.nan)
    return np.array(means)


def main():
    data = np.load(f"{OUTD}/pentad_von_eof2.npz", allow_pickle=True)
    von_pent = data["von_pent"]
    eof2_proj = data["eof2_proj"]
    t_str = data["t_pent"]
    t_month = np.array([int(s[5:7]) for s in t_str])
    t_year = np.array([int(s[:4]) for s in t_str])
    nt = len(von_pent)

    ja = (t_month >= 7) & (t_month <= 8)
    lags = np.arange(-8, 9)
    lag_days = lags * 5

    # ---- Check 1: All pentads vs TRUE onset only ----
    print("=== Check 1: All pentads vs TRUE onset ===")

    # All pentads with VON >= 33N
    all_von = np.where(ja & (von_pent >= 33))[0]
    print(f"  All VON pentads: {len(all_von)}")

    # TRUE onset: first pentad of each consecutive VON episode
    von_flag = ja & (von_pent >= 33)
    true_onset = []
    for i in range(nt):
        if von_flag[i]:
            if i == 0 or not von_flag[i - 1]:
                true_onset.append(i)
    true_onset = np.array(true_onset)
    print(f"  TRUE onset (first pentad of each episode): {len(true_onset)}")

    # Episode duration distribution
    durations = []
    i = 0
    while i < nt:
        if von_flag[i]:
            start = i
            while i < nt and von_flag[i]:
                i += 1
            durations.append(i - start)
        else:
            i += 1
    print(f"  Episodes: {len(durations)}, mean duration: {np.mean(durations):.1f} pentads, "
          f"median: {np.median(durations):.0f}, max: {np.max(durations)}")

    comp_all = composite_eof2(all_von, eof2_proj, nt, lags)
    comp_onset = composite_eof2(true_onset, eof2_proj, nt, lags)

    peak_all = lags[np.nanargmax(comp_all)]
    peak_onset = lags[np.nanargmax(comp_onset)]
    print(f"  All pentads peak: lag={peak_all:+d} ({peak_all*5:+d}d), EOF2={np.nanmax(comp_all):.3f}")
    print(f"  TRUE onset peak:  lag={peak_onset:+d} ({peak_onset*5:+d}d), EOF2={np.nanmax(comp_onset):.3f}")

    # ---- Check 2: Null test (1000 random draws) ----
    print("\n=== Check 2: Null test (1000 random draws) ===")
    rng = np.random.default_rng(42)
    ja_idx = np.where(ja)[0]
    n_null = 1000
    null_composites = np.full((n_null, len(lags)), np.nan)
    n_events = len(true_onset)

    for trial in range(n_null):
        rand_idx = rng.choice(ja_idx, size=n_events, replace=False)
        null_composites[trial] = composite_eof2(rand_idx, eof2_proj, nt, lags)

    null_mean = np.nanmean(null_composites, axis=0)
    null_p95 = np.nanpercentile(null_composites, 97.5, axis=0)
    null_p05 = np.nanpercentile(null_composites, 2.5, axis=0)
    null_p99 = np.nanpercentile(null_composites, 99.5, axis=0)
    null_p01 = np.nanpercentile(null_composites, 0.5, axis=0)

    print(f"  Null mean at lag=0: {null_mean[lags==0][0]:.3f}")
    print(f"  Null 95% CI at lag=0: [{null_p05[lags==0][0]:.3f}, {null_p95[lags==0][0]:.3f}]")
    print(f"  Observed (onset) at lag=0: {comp_onset[lags==0][0]:.3f}")

    # Check significance at each lag
    print(f"\n  {'lag':>4s} {'obs':>7s} {'null_lo':>8s} {'null_hi':>8s} {'sig':>4s}")
    for i, lag in enumerate(lags):
        sig = "**" if comp_onset[i] > null_p99[i] or comp_onset[i] < null_p01[i] else \
              "*" if comp_onset[i] > null_p95[i] or comp_onset[i] < null_p05[i] else ""
        print(f"  {lag:>+4d} {comp_onset[i]:>+7.3f} {null_p05[i]:>+8.3f} {null_p95[i]:>+8.3f} {sig:>4s}")

    # ---- Check 3: Bootstrap CI for peak location ----
    print("\n=== Check 3: Bootstrap CI for peak lag ===")
    n_boot = 1000
    peak_lags_boot = []
    for trial in range(n_boot):
        boot_idx = rng.choice(true_onset, size=len(true_onset), replace=True)
        boot_comp = composite_eof2(boot_idx, eof2_proj, nt, lags)
        peak_lags_boot.append(lags[np.nanargmax(boot_comp)])

    peak_lags_boot = np.array(peak_lags_boot)
    print(f"  Bootstrap peak lag: mean={np.mean(peak_lags_boot):.1f}, "
          f"median={np.median(peak_lags_boot):.0f}")
    print(f"  95% CI: [{np.percentile(peak_lags_boot, 2.5):.0f}, "
          f"{np.percentile(peak_lags_boot, 97.5):.0f}]")
    print(f"  Peak at lag=0 fraction: {(peak_lags_boot == 0).mean()*100:.1f}%")
    print(f"  Peak at lag>0 fraction: {(peak_lags_boot > 0).mean()*100:.1f}%")
    print(f"  Peak at lag<0 fraction: {(peak_lags_boot < 0).mean()*100:.1f}%")

    # ---- PLOT ----
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    fig.subplots_adjust(left=0.05, right=0.97, top=0.90, bottom=0.12, wspace=0.28)

    # (a) All vs TRUE onset
    ax = axes[0]
    ax.plot(lag_days, comp_all, "o-", color="#888", lw=2, markersize=6,
            label=f"All VON pentads (n={len(all_von)})")
    ax.plot(lag_days, comp_onset, "s-", color="#C62828", lw=2.5, markersize=7,
            label=f"TRUE onset only (n={len(true_onset)})")
    ax.axhline(0, color="#999", lw=0.8)
    ax.axvline(0, color="#E67E22", lw=2.5, ls="--", alpha=0.7, label="VON onset")
    ax.legend(fontsize=12, loc="upper left", frameon=False)
    ax.set_xlabel("Lag from VON onset (days)")
    ax.set_ylabel("EOF2 composite mean")
    ax.set_title("(a) All pentads vs TRUE onset", loc="left", fontweight="bold", pad=5)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # (b) TRUE onset + null CI
    ax = axes[1]
    ax.fill_between(lag_days, null_p05, null_p95, color="#cccccc", alpha=0.5,
                    label="Null 95% CI")
    ax.fill_between(lag_days, null_p01, null_p99, color="#eeeeee", alpha=0.5,
                    label="Null 99% CI")
    ax.plot(lag_days, null_mean, "--", color="#aaa", lw=1.5, label="Null mean")
    ax.plot(lag_days, comp_onset, "s-", color="#C62828", lw=2.5, markersize=7,
            label=f"TRUE onset (n={len(true_onset)})")
    ax.axhline(0, color="#999", lw=0.8)
    ax.axvline(0, color="#E67E22", lw=2.5, ls="--", alpha=0.7)
    ax.legend(fontsize=11, loc="upper left", frameon=False)
    ax.set_xlabel("Lag from VON onset (days)")
    ax.set_ylabel("EOF2 composite mean")
    ax.set_title("(b) vs Null distribution (1000 random)", loc="left",
                 fontweight="bold", pad=5)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    # (c) Bootstrap peak lag histogram
    ax = axes[2]
    bins = np.arange(-8.5, 9.5, 1)
    ax.hist(peak_lags_boot, bins=bins, color="#C62828", alpha=0.7, edgecolor="k",
            linewidth=0.5)
    ax.axvline(0, color="#E67E22", lw=2.5, ls="--", alpha=0.7, label="VON onset")
    ax.axvline(np.median(peak_lags_boot), color="k", lw=2, label=f"Median={np.median(peak_lags_boot):.0f}")
    ax.set_xlabel("Peak lag (pentads)")
    ax.set_ylabel("Bootstrap count")
    ax.set_title("(c) Bootstrap peak lag distribution", loc="left",
                 fontweight="bold", pad=5)
    ax.text(0.95, 0.95,
            f"Peak>0: {(peak_lags_boot>0).mean()*100:.0f}%\n"
            f"Peak=0: {(peak_lags_boot==0).mean()*100:.0f}%\n"
            f"Peak<0: {(peak_lags_boot<0).mean()*100:.0f}%",
            transform=ax.transAxes, fontsize=14, va="top", ha="right",
            fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7,
                      boxstyle="round,pad=0.3"))
    ax.legend(fontsize=12, loc="upper left", frameon=False)
    ax.grid(axis="y", color="#D0D0D0", lw=0.35, alpha=0.65)
    despine(ax)

    for ext in ["png", "pdf"]:
        p = f"{QUALITY_OUT}/Fig_EOF2_VON_verification.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"Saved: {p}")
    plt.close()


if __name__ == "__main__":
    main()
