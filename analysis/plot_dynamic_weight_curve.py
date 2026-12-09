import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "tools")
from dynamic_fusion_controller import visibility_to_camera_weight, VIS_HEALTHY_M, VIS_FLOOR_M

with open("reweight_sweep.json") as f:
    rw = json.load(f)

# empirically-best weight at each tested visibility (highest mAP in the sweep)
tested_best = {}
for vis in [100.0, 50.0]:
    rows = [r for r in rw if r["visibility"] == vis]
    best = max(rows, key=lambda r: r["mAP"])
    tested_best[vis] = best["camera_weight"]

vis_grid = np.logspace(np.log10(30), np.log10(10000), 300)
weights = [visibility_to_camera_weight(v) for v in vis_grid]

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.plot(vis_grid, weights, "-", color="#2ca02c", linewidth=2, label="calibrated weight function (this design)")
ax.scatter([100, 50], [tested_best[100.0], tested_best[50.0]], color="#d62728", zorder=5, s=80,
           label="empirically-best weight from reweight_sweep.json (validated)")
ax.axvline(69.5, color="gray", linestyle=":", label="measured fusion/LiDAR-only crossover (~69.5m)")
ax.axvspan(30, VIS_FLOOR_M, alpha=0.08, color="red", label="extrapolated region (no reweight data below 50m)")
ax.set_xscale("log")
ax.invert_xaxis()
ax.set_xlabel("Visibility (m, log scale, worse -->)")
ax.set_ylabel("Camera branch weight")
ax.set_ylim(0.4, 1.05)
ax.set_title("Live camera-weight controller vs. the two validated data points it was calibrated on")
ax.legend(fontsize=8, loc="lower right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("dynamic_weight_curve.png", dpi=140)
print("saved dynamic_weight_curve.png")
