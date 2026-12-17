"""Summary plots for the MDP benchmark CSVs in log/mdp_benchmark/ (see mdp_benchmark.py)."""

import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parent.parent
out_dir = project_root / "log" / "mdp_benchmark"

BLUE, ORANGE, GRAY, TEXT2 = "#257de0", "#f47230", "#999999", "#666666"
MEM_LIMIT_GIB, TIME_LIMIT_H = 16, 24

df = pd.concat(map(pd.read_csv, sorted(glob.glob(str(out_dir / "task_*.csv")))))
df["peak_gib"] = df.peak_rss_mb / 1024
df["P_gib"] = df.P_mb / 1024
df["total_h"] = df.total_s / 3600

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRAY, "xtick.color": TEXT2, "ytick.color": TEXT2})
fig, axes = plt.subplots(2, 2, figsize=(12, 9))


def limit_line(ax, y, label):
    ax.axhline(y, color=GRAY, ls="--", lw=1)
    ax.text(ax.get_xlim()[0], y, f" {label}", va="bottom", color=TEXT2, fontsize=9)


# --- Top row: 8 genotypes, L=3 (2187 states), varying drugs ---
d = df[(df.genotypes == 8) & (df.L == 3)]
D = np.array([0, 450])

ax = axes[0, 0]
b, a = np.polyfit(d.drugs, d.peak_gib, 1)
c, e = np.polyfit(d.drugs, d.P_gib, 1)
ax.plot(D, a + b * D, color=BLUE, lw=1, ls=":")
ax.plot(D, e + c * D, color=ORANGE, lw=1, ls=":")
ax.scatter(d.drugs, d.peak_gib, s=40, color=BLUE, edgecolor="white", lw=1, zorder=3, label="Peak RAM (process)")
ax.scatter(d.drugs, d.P_gib, s=40, color=ORANGE, edgecolor="white", lw=1, zorder=3, label="Stored transition matrices P")
ax.set_xlim(0, 450)
ax.set_ylim(0, 18)
limit_line(ax, MEM_LIMIT_GIB, "16 GiB job limit")
ax.text(440, a + b * 440, f"{b * 1024:.0f} MiB/drug", color=TEXT2, ha="right", va="bottom", fontsize=9)
ax.text(440, e + c * 440, f"{c * 1024:.1f} MiB/drug", color=TEXT2, ha="right", va="top", fontsize=9)
ax.set_xlabel("Drugs")
ax.set_ylabel("Memory (GiB)")
ax.set_title("Memory vs drugs  (8 genotypes, L=3, 2187 states)\ndotted = linear fit, extrapolated past 200 drugs", loc="left")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.82))

ax = axes[0, 1]
per_drug = d.total_s / d.drugs / 3600
for rate, name, x in ((per_drug.min(), "fastest", 445), (per_drug.max(), "slowest", 330)):
    ax.plot(D, rate * D, color=GRAY, lw=1, ls=":")
    ax.text(x, rate * x, f"{name} observed rate\n({rate * 3600:.0f} s/drug)  ", color=TEXT2,
            ha="right", va="bottom", fontsize=9)
ax.scatter(d.drugs, d.total_h, s=40, color=BLUE, edgecolor="white", lw=1, zorder=3)
ax.set_xlim(0, 450)
ax.set_ylim(0, 70)
limit_line(ax, TIME_LIMIT_H, "24 h job limit")
ax.set_xlabel("Drugs")
ax.set_ylabel("Total time, build + solve (h)")
ax.set_title("Runtime vs drugs  (8 genotypes, L=3)\nspread at equal drugs: likely node-to-node speed", loc="left")
for x in (300, 400):
    ax.text(x, 1, "no result", ha="center", color=TEXT2, fontsize=9)

# --- Bottom row: per-drug cost vs number of states ---
g = df.assign(build_per_drug=df.build_s / df.drugs, P_mib_per_drug=df.P_mb / df.drugs)
labels = {64: "4 genotypes\nL=4", 128: "8 genotypes\nL=2", 2187: "8 genotypes\nL=3"}

for ax, col, ylabel, title in (
    (axes[1, 0], "build_per_drug", "Build time per drug (s)", "Transition-matrix build time vs states"),
    (axes[1, 1], "P_mib_per_drug", "Stored P per drug (MiB)", "Transition-matrix size vs states"),
):
    ax.scatter(g.states, g[col], s=40, color=BLUE, edgecolor="white", lw=1, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(30, 40000)
    for s, lab in labels.items():
        ax.annotate(lab, (s, g.loc[g.states == s, col].max()), textcoords="offset points",
                    xytext=(0, 8), ha="center", color=TEXT2, fontsize=8)
    ax.axvline(16384, color=GRAY, ls="--", lw=1)
    ax.text(16384, ax.get_ylim()[0], " 8 genotypes, L=4:\n out of memory at\n 16 GiB, every run",
            color=TEXT2, fontsize=8, va="bottom")
    ax.set_xlabel("MDP states, L^(genotypes - 1)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")

# Reference slopes anchored on the 8-genotype L=3 point.
ref = g[g.states == 2187]
s = np.array([40, 16384])
axes[1, 0].plot(s, ref.build_per_drug.median() * (s / 2187) ** 3, color=GRAY, lw=1, ls=":")
axes[1, 0].text(60, ref.build_per_drug.median() * (60 / 2187) ** 3, "states³", color=TEXT2, fontsize=9, va="top")
axes[1, 1].plot(s, ref.P_mib_per_drug.median() * (s / 2187) ** 2, color=GRAY, lw=1, ls=":")
axes[1, 1].text(60, ref.P_mib_per_drug.median() * (60 / 2187) ** 2, "states²", color=TEXT2, fontsize=9, va="top")

fig.suptitle(f"SHEPHERD MDP benchmark: random RMF landscapes, max Ns = 0.1, "
             f"single-threaded, {len(df)} completed runs (seeds 0-2)", x=0.01, ha="left", fontsize=12)
plt.tight_layout()
out = out_dir / "mdp_benchmark_summary.png"
plt.savefig(out, dpi=200)
print(f"Saved {out}")
