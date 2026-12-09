import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("vis_merged_dense.json") as f:
    d = json.load(f)

vis_x = sorted([float(v) for v in d["L"].keys()], reverse=True)
L = [d["L"][str(v) if str(v) in d["L"] else v] for v in vis_x]
# json keys got stringified as floats like "50.0"
L = [d["L"][f"{v}"] for v in vis_x]
C = [d["C"][f"{v}"] for v in vis_x]
F = [d["F"][f"{v}"] for v in vis_x]

NOISE_BAND = 0.01  # mAP; below this |F-L| difference we call it statistically tied (see cudnn-noise discussion)

fig, ax = plt.subplots(figsize=(11, 6.5))
ax.plot(vis_x, F, "D-", color="#2ca02c", linewidth=2.5, markersize=7, label="BEVFusion (fused)", zorder=5)
ax.plot(vis_x, L, "o-", color="#1f77b4", linewidth=1.5, markersize=6, label="LiDAR-only")
ax.plot(vis_x, C, "s--", color="#d62728", linewidth=1.5, markersize=6, label="Camera-only")

# shade the noisy "tied" zone explicitly instead of claiming a single crossover point
tied_xs = [v for v, f, l in zip(vis_x, F, L) if abs(f - l) <= NOISE_BAND]
if tied_xs:
    ax.axvspan(min(tied_xs) * 0.93, max(tied_xs) * 1.08, color="gray", alpha=0.15,
               label=f"fused vs LiDAR-only tied within noise\n(60-80m, |diff|<{NOISE_BAND})")

ax.set_xscale("log")
ax.invert_xaxis()
vis_labels_pos = [10000, 3000, 1000, 500, 200, 100, 90, 80, 70, 60, 50]
vis_labels_txt = ["10000\nclear", "3000\nmist", "1000\nmist bnd", "500\nfog", "200\ndense fog bnd(CWA)",
                   "100", "90", "80", "70", "60", "50\next.dense fog"]
ax.set_xticks(vis_labels_pos)
ax.set_xticklabels(vis_labels_txt, fontsize=8)
ax.set_xlabel("Visibility (m, log scale, worse -->) -- CWA fog categories, dense-sampled 50-100m")
ax.set_ylabel("mAP (nuScenes-mini val, 81 samples)")
ax.set_title(
    "Fusion vs. single sensors under fog, densely sampled near the transition zone\n"
    "(60/70/80/90m added -- the earlier '69.5m crossover' was a 2-point linear-interpolation artifact, not a real measured point)"
)
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("fusion_superiority_densegrid.png", dpi=140)
print("saved fusion_superiority_densegrid.png")

print("\nfinal table:")
for v, l, c, f in zip(vis_x, L, C, F):
    print(f"  vis={v:>7.0f}m  L={l:.4f}  C={c:.4f}  F={f:.4f}  F-L={f-l:+.4f}")
