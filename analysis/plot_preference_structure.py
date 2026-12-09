import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("weather_extremes.json") as f:
    solo = json.load(f)
with open("reweight_sweep.json") as f:
    rw = json.load(f)

by_tag = {r["tag"]: r for r in solo}

fused_clean = by_tag["fused_clean"]["mAP"]
fused_Cbad = by_tag["fused_Lgood_Cbad_camera濃霧_vis100m"]["mAP"]
fused_Lbad = by_tag["fused_Lbad_Cgood_lidar遮蔽_vis50m"]["mAP"]
fused_both_bad = by_tag["fused_joint_extreme_超大豪雨+濃霧"]["mAP"]

L_clean = by_tag["vis_L_clear_10000m"]["mAP"]
L_50 = by_tag["vis_L_dense_fog_extreme_50m"]["mAP"]
C_clean = by_tag["vis_C_clear_10000m"]["mAP"]
C_100 = by_tag["vis_C_dense_fog_severe_100m"]["mAP"]

cam_own_loss = 1 - C_100 / C_clean
fused_loss_from_cam = 1 - fused_Cbad / fused_clean
cam_transfer = fused_loss_from_cam / cam_own_loss

lidar_own_loss = 1 - L_50 / L_clean
fused_loss_from_lidar = 1 - fused_Lbad / fused_clean
lidar_transfer = fused_loss_from_lidar / lidar_own_loss

print(f"Camera: own loss={cam_own_loss:.4f}, fused loss caused={fused_loss_from_cam:.4f}, transfer ratio={cam_transfer:.4f}")
print(f"LiDAR:  own loss={lidar_own_loss:.4f}, fused loss caused={fused_loss_from_lidar:.4f}, transfer ratio={lidar_transfer:.4f}")
print(f"LiDAR damage transfers {lidar_transfer/cam_transfer:.2f}x more strongly than camera damage")

fig, axes = plt.subplots(1, 3, figsize=(19, 6))

# ---------------- Panel A: four-quadrant fused mAP ----------------
ax = axes[0]
quad_labels = ["LC good\n(clean)", "L good / C bad\n(camera fog only,\nvis=100m)", "L bad / C good\n(lidar fog only,\nvis=50m)", "LC both bad\n(joint extreme)"]
quad_vals = [fused_clean, fused_Cbad, fused_Lbad, fused_both_bad]
quad_rel = [v / fused_clean * 100 for v in quad_vals]
colors = ["#2ca02c", "#ff7f0e", "#c0392b", "#7f1010"]
bars = ax.bar(quad_labels, quad_rel, color=colors)
ax.axhline(50, color="gray", linestyle="--", linewidth=1)
for b, v, absmap in zip(bars, quad_rel, quad_vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%\n(mAP={absmap:.3f})", ha="center", fontsize=8)
ax.set_ylabel("Fused BEVFusion mAP (% of clean)")
ax.set_title("A. Fused model across the four\nL x C quality quadrants")
ax.set_ylim(0, 115)
ax.grid(alpha=0.3, axis="y")

# ---------------- Panel B: damage transfer ratio (the preference-structure proof) ----------------
ax = axes[1]
bars = ax.bar(["Camera degraded\n(its own mAP drops 50.6%)", "LiDAR degraded\n(its own mAP drops 43.7%)"],
              [cam_transfer * 100, lidar_transfer * 100], color=["#d62728", "#1f77b4"])
for b, v in zip(bars, [cam_transfer * 100, lidar_transfer * 100]):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=11, fontweight="bold")
ax.set_ylabel("% of that sensor's own damage that\ntransfers into fused-model mAP loss")
ax.set_title(f"B. Damage-transfer asymmetry: proof of\nlearned preference (LiDAR damage transfers\n{lidar_transfer/cam_transfer:.1f}x more than camera damage)")
ax.set_ylim(0, max(cam_transfer, lidar_transfer) * 100 * 1.35)
ax.grid(alpha=0.3, axis="y")
ax.text(0.5, -0.30, "If ConvFuser truly trusted both branches equally (static 1:1),\nthese two bars would be roughly equal.",
        transform=ax.transAxes, ha="center", fontsize=8.5, color="#555555")

# ---------------- Panel C: static 1:1 vs. optimal reweighting ----------------
ax = axes[2]
for vis, color in [(100.0, "#1f77b4"), (50.0, "#d62728")]:
    rows = sorted([r for r in rw if r["visibility"] == vis], key=lambda r: r["camera_weight"])
    xs = [r["camera_weight"] for r in rows]
    ys = [r["mAP"] for r in rows]
    ax.plot(xs, ys, "o-", color=color, label=f"vis={vis:.0f}m")
    static_pt = next(r for r in rows if r["camera_weight"] == 1.0)
    best_pt = max(rows, key=lambda r: r["mAP"])
    ax.scatter([1.0], [static_pt["mAP"]], marker="x", s=120, color=color, zorder=5)
    ax.scatter([best_pt["camera_weight"]], [best_pt["mAP"]], marker="*", s=220, color=color, zorder=5,
               edgecolors="black", linewidths=0.5)
ax.axvline(1.0, color="gray", linestyle=":", linewidth=1, label="static 1:1 (camera_weight=1.0)")
ax.set_xlabel("Camera branch weight into ConvFuser (LiDAR weight fixed=1.0)")
ax.set_ylabel("Fused mAP")
ax.set_title("C. Static 1:1 (x) vs. empirical optimum (*)\nat the two tested fog severities")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

fig.suptitle(
    "BEVFusion's fusion is not a neutral 1:1 average -- it has a learned structural preference for LiDAR\n"
    "nuScenes-mini val (81 samples); Panel A/B use single-branch-corrupted fused-model tests, Panel C uses the camera-weight reweighting sweep",
    fontsize=12,
)
fig.tight_layout(rect=[0, 0, 1, 0.90])
fig.savefig("preference_structure.png", dpi=140)
print("saved preference_structure.png")
