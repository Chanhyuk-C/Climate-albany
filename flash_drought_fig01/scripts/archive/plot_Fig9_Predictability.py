#!/usr/bin/env python3
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
ROOT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
OUT = ROOT + "/FINAL_QUALITY"
CSV = ROOT + "/VOE_VON_HFD_LOYO_predictability.csv"
COLORS = {"SE China": "#C62828", "Korea": "#1455A3", "Japan": "#2E7D32"}

df = pd.read_csv(CSV)
fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
for region in ["SE China", "Korea", "Japan"]:
    d = df[df.target == region]
    axes[0].plot(d.lead_days, d.AUC_full, marker="o", lw=2.1,
                 color=COLORS[region], label=region)
    axes[0].plot(d.lead_days, d.AUC_base, ls="--", lw=1.1,
                 color=COLORS[region], alpha=.45)
    axes[1].plot(d.lead_days, d.delta_AUC, marker="o", lw=2.1,
                 color=COLORS[region], label=region)
axes[0].axhline(.5, color="#777", lw=.8, ls=":")
axes[0].set_ylim(.48, .78); axes[0].set_ylabel("LOYO ROC AUC")
axes[0].set_title("(a) Out-of-sample HFD prediction", loc="left", fontweight="bold")
axes[0].legend(frameon=False, ncol=3, loc="upper right")
axes[0].text(.98, .95, "solid: VOE/VON + baseline\ndashed: seasonal/trend baseline",
             transform=axes[0].transAxes, ha="right", va="top", fontsize=9,
             bbox=dict(facecolor="white", edgecolor="none", alpha=.72))
axes[1].axhline(0, color="#555", lw=.8)
axes[1].axvline(15, color="#999", lw=.8, ls="--")
axes[1].fill_between([5, 15], -.03, .15, color="#E8F0E8", alpha=.55, zorder=0)
axes[1].set_ylim(-.03, .15); axes[1].set_ylabel("Incremental skill, ΔAUC")
axes[1].set_title("(b) Skill added by VOE/VON", loc="left", fontweight="bold")
axes[1].text(10, .138, "potential 5–15-day window", ha="center", fontsize=9)
for ax in axes:
    ax.set_xlabel("Lead time (days)"); ax.set_xticks([5,10,15,20,25,30])
    ax.grid(axis="y", color="#D5D5D5", lw=.45, alpha=.7)
    ax.spines[["top","right"]].set_visible(False)
fig.suptitle("Cross-validated predictability of regional HFD from VOE and VON",
             fontsize=15, fontweight="bold", y=.99)
fig.tight_layout(rect=[0,0,1,.95])
for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/Fig9_VOE_VON_Predictability.{ext}", dpi=450,
                bbox_inches="tight", pad_inches=.04, facecolor="white")
plt.close(fig)
