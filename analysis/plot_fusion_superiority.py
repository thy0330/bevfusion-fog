import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("weather_extremes.json") as f:
    solo = json.load(f)
with open("weather_fused_joint.json") as f:
    fused = json.load(f)
with open("vis_merged_dense.json") as f:
    dense = json.load(f)

rain_L = sorted([r for r in solo if r["tag"].startswith("rain_L_")], key=lambda r: r["rain_rate"])
rain_C = sorted([r for r in solo if r["tag"].startswith("rain_C_")], key=lambda r: r["rain_rate"])
rain_F = sorted([r for r in fused if r["tag"].startswith("fusedboth_rain_")], key=lambda r: r["rain_rate"])
rain_x = [r["rain_rate"] for r in rain_L]

vis_x = sorted([float(v) for v in dense["L"].keys()], reverse=True)
vis_L = [dense["L"][f"{v}"] for v in vis_x]
vis_C = [dense["C"][f"{v}"] for v in vis_x]
vis_F = [dense["F"][f"{v}"] for v in vis_x]

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# ---------------- Panel A: rain intensity ----------------
ax = axes[0]
ax.plot(rain_x, [r["mAP"] for r in rain_F], "D-", color="#2ca02c", linewidth=2.5, markersize=8, label="BEVFusion (LiDAR+Camera fused)", zorder=5)
ax.plot(rain_x, [r["mAP"] for r in rain_L], "o--", color="#1f77b4", linewidth=1.5, label="LiDAR-only")
ax.plot(rain_x, [r["mAP"] for r in rain_C], "s--", color="#d62728", linewidth=1.5, label="Camera-only")
ax.fill_between(rain_x, [r["mAP"] for r in rain_F], [max(l["mAP"], c["mAP"]) for l, c in zip(rain_L, rain_C)],
                 color="#2ca02c", alpha=0.12, label="fusion's margin over best single sensor")
labels = ["0\nclear", "5\nlight", "15\nmoderate", "40\nheavy\n(CWA大雨)", "60\ntorrential\n(CWA豪雨)",
          "90\next.torr.\n(CWA大豪雨)", "130\nsuper torr.\n(CWA超大豪雨)"]
ax.set_xticks(rain_x)
ax.set_xticklabels(labels, fontsize=8)
ax.set_xlabel("Rain intensity (mm/hr) -- CWA rainfall categories")
ax.set_ylabel("mAP (nuScenes-mini val, 81 samples)")
ax.set_title("A. Rain intensity: fusion vs. single sensors\n(both sensors corrupted at matching rain rate)")
ax.set_ylim(0, 0.65)
ax.legend(fontsize=8, loc="center left")
ax.grid(alpha=0.3)

# ---------------- Panel B: visibility / fog intensity (dense grid) ----------------
ax = axes[1]
ax.plot(vis_x, vis_F, "D-", color="#2ca02c", linewidth=2.5, markersize=7, label="BEVFusion (LiDAR+Camera fused)", zorder=5)
ax.plot(vis_x, vis_L, "o--", color="#1f77b4", linewidth=1.5, markersize=5, label="LiDAR-only")
ax.plot(vis_x, vis_C, "s--", color="#d62728", linewidth=1.5, markersize=5, label="Camera-only")
ax.fill_between(vis_x, vis_F, [max(l, c) for l, c in zip(vis_L, vis_C)],
                 color="#2ca02c", alpha=0.12, label="fusion's margin over best single sensor")
ax.set_xscale("log")
ax.invert_xaxis()
vis_ticks = [10000, 3000, 1000, 500, 200, 100, 90, 80, 70, 60, 50]
vis_labels = ["10000\nclear", "3000\nmist", "1000\nmist bnd", "500\nfog", "200\ndense fog bnd\n(CWA濃霧)",
              "100", "90", "80", "70", "60", "50\next.dense fog"]
ax.set_xticks(vis_ticks)
ax.set_xticklabels(vis_labels, fontsize=7.5)
ax.set_xlabel("Visibility (m, log scale, worse -->) -- CWA fog categories")
ax.set_ylabel("mAP (nuScenes-mini val, 81 samples)")
ax.set_title("B. Fog / visibility: fusion vs. single sensors\n(both sensors corrupted at matching visibility)")
ax.set_ylim(0, 0.65)
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.3)

fig.suptitle(
    "Does sensor fusion actually beat single-modality detection? -- BEVFusion vs. LiDAR-only vs. Camera-only\n"
    "nuScenes-mini val (81 samples), synthetic CWA-calibrated rain / fog corruption applied to both sensors together",
    fontsize=12,
)
fig.tight_layout(rect=[0, 0, 1, 0.90])
fig.savefig("fusion_superiority.png", dpi=140)
print("saved fusion_superiority.png")
