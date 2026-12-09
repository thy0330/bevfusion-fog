import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

with open("weather_extremes.json") as f:
    data = json.load(f)

by_tag = {r["tag"]: r for r in data}


def series(prefix):
    rows = [r for r in data if r["tag"].startswith(prefix)]
    return rows


rain_L = sorted(series("rain_L_"), key=lambda r: r["rain_rate"])
rain_C = sorted(series("rain_C_"), key=lambda r: r["rain_rate"])
vis_L = sorted(series("vis_L_"), key=lambda r: r["visibility"])
vis_C = sorted(series("vis_C_"), key=lambda r: r["visibility"])

L_clean = by_tag["rain_L_clean_0mmhr"]["mAP"]
C_clean = by_tag["rain_C_clean_0mmhr"]["mAP"]
fused_clean = by_tag["fused_clean"]["mAP"]

print(f"L_clean(standalone)={L_clean:.4f}  C_clean(standalone)={C_clean:.4f}  fused_clean={fused_clean:.4f}")


def find_collapse(xs, ys, threshold=0.5, extrapolate_label=""):
    """xs increasing severity, ys = relative mAP (0-1). Returns (x_at_threshold, note)."""
    for i in range(1, len(xs)):
        if ys[i - 1] >= threshold > ys[i]:
            # linear interpolation between i-1 and i
            frac = (ys[i - 1] - threshold) / (ys[i - 1] - ys[i])
            x_interp = xs[i - 1] + frac * (xs[i] - xs[i - 1])
            return x_interp, "interpolated"
    # not crossed -> extrapolate from last two points
    if len(xs) >= 2 and ys[-1] < ys[-2]:
        slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        if slope != 0:
            x_extrap = xs[-1] + (threshold - ys[-1]) / slope
            return x_extrap, "extrapolated (beyond tested range)"
    return None, "not reached / not monotonic"


rain_x = [r["rain_rate"] for r in rain_L]
L_rain_rel = [r["mAP"] / L_clean for r in rain_L]
C_rain_rel = [r["mAP"] / C_clean for r in rain_C]

vis_x = [r["visibility"] for r in vis_L]  # ascending visibility = descending severity
L_vis_rel = [r["mAP"] / L_clean for r in vis_L]
C_vis_rel = [r["mAP"] / C_clean for r in vis_C]
# severity must increase for find_collapse; reverse order (clear -> dense fog) and use 1/visibility as x
sev_order = list(range(len(vis_x) - 1, -1, -1))  # reverse indices: clear first -> dense fog last
inv_vis_x = [1.0 / vis_x[i] for i in sev_order]
L_vis_rel_ordered = [L_vis_rel[i] for i in sev_order]
C_vis_rel_ordered = [C_vis_rel[i] for i in sev_order]

c_rain_collapse_x, c_rain_note = find_collapse(rain_x, C_rain_rel)
l_rain_collapse_x, l_rain_note = find_collapse(rain_x, L_rain_rel)

c_vis_collapse_inv, c_vis_note = find_collapse(inv_vis_x, C_vis_rel_ordered)
l_vis_collapse_inv, l_vis_note = find_collapse(inv_vis_x, L_vis_rel_ordered)
c_vis_collapse = 1.0 / c_vis_collapse_inv if c_vis_collapse_inv else None
l_vis_collapse = 1.0 / l_vis_collapse_inv if l_vis_collapse_inv else None

print(f"\nCamera collapse (<50% own baseline) under RAIN alone: {c_rain_collapse_x} mm/hr ({c_rain_note})")
print(f"LiDAR  collapse (<50% own baseline) under RAIN alone: {l_rain_collapse_x} ({l_rain_note})")
print(f"Camera collapse (<50% own baseline) under FOG alone: visibility={c_vis_collapse} m ({c_vis_note})")
print(f"LiDAR  collapse (<50% own baseline) under FOG alone: visibility={l_vis_collapse} m ({l_vis_note})")

results_summary = {
    "L_clean_standalone_mAP": L_clean,
    "C_clean_standalone_mAP": C_clean,
    "fused_clean_mAP": fused_clean,
    "camera_collapse_rain_mmhr": c_rain_collapse_x,
    "camera_collapse_rain_note": c_rain_note,
    "lidar_collapse_rain_mmhr": l_rain_collapse_x,
    "lidar_collapse_rain_note": l_rain_note,
    "camera_collapse_visibility_m": c_vis_collapse,
    "camera_collapse_visibility_note": c_vis_note,
    "lidar_collapse_visibility_m": l_vis_collapse,
    "lidar_collapse_visibility_note": l_vis_note,
    "fused_quadrant_points": {
        "LC_good_clean": by_tag["fused_clean"]["mAP"],
        "L_good_C_bad_camera_fog100m": by_tag["fused_Lgood_Cbad_camera濃霧_vis100m"]["mAP"],
        "L_bad_C_good_lidar_fog50m": by_tag["fused_Lbad_Cgood_lidar遮蔽_vis50m"]["mAP"],
        "LC_bad_joint_extreme": by_tag["fused_joint_extreme_超大豪雨+濃霧"]["mAP"],
    },
}
with open("weather_extremes_summary.json", "w") as f:
    json.dump(results_summary, f, indent=2, ensure_ascii=False)
print("\nSaved weather_extremes_summary.json")

# ----------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------
fig = plt.figure(figsize=(16, 11))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])

# --- Panel A: rain sweep ---
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(rain_x, [v * 100 for v in L_rain_rel], "o-", color="#1f77b4", label="LiDAR-only (standalone)")
ax1.plot(rain_x, [v * 100 for v in C_rain_rel], "s-", color="#d62728", label="Camera-only (standalone)")
ax1.axhline(50, color="gray", linestyle="--", linewidth=1, label="50% collapse threshold")
cwa_rain_labels = ["0\n(clear)", "5\n(light)", "15\n(moderate)", "40\n(heavy\nCWA:da-yu)",
                    "60\n(torrential\nCWA:hao-yu)", "90\n(ext.torr.\nCWA:da-hao-yu)", "130\n(super torr.\nCWA:chao-da-hao-yu)"]
ax1.set_xticks(rain_x)
ax1.set_xticklabels(cwa_rain_labels, fontsize=8)
ax1.set_xlabel("Rain rate (mm/hr) -- CWA rainfall categories")
ax1.set_ylabel("Relative mAP (% of own clean baseline)")
ax1.set_title("A. Detection quality vs. RAIN intensity (visibility held clear)")
ax1.set_ylim(0, 105)
ax1.legend(fontsize=8, loc="lower left")
ax1.grid(alpha=0.3)

# --- Panel B: visibility sweep ---
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(vis_x, [v * 100 for v in L_vis_rel], "o-", color="#1f77b4", label="LiDAR-only (standalone)")
ax2.plot(vis_x, [v * 100 for v in C_vis_rel], "s-", color="#d62728", label="Camera-only (standalone)")
ax2.axhline(50, color="gray", linestyle="--", linewidth=1, label="50% collapse threshold")
ax2.set_xscale("log")
ax2.invert_xaxis()
cwa_vis_ticks = [10000, 3000, 1000, 500, 200, 100, 50]
cwa_vis_labels = ["10000\nclear", "3000\nmist", "1000\nmist bnd", "500\nfog",
                   "200\ndense fog bnd\n(CWA:nong-wu)", "100\ndense fog", "50\next.dense fog"]
ax2.set_xticks(cwa_vis_ticks)
ax2.set_xticklabels(cwa_vis_labels, fontsize=8)
ax2.set_xlabel("Visibility (m, log scale, worse -->) -- CWA fog categories")
ax2.set_ylabel("Relative mAP (% of own clean baseline)")
ax2.set_title("B. Detection quality vs. VISIBILITY / FOG (rain held at 0)")
ax2.set_ylim(0, 105)
ax2.legend(fontsize=8, loc="upper left")
ax2.grid(alpha=0.3)

# --- Panel C: fused-model 4-quadrant bars ---
ax3 = fig.add_subplot(gs[1, 0])
quad_labels = [
    "LC good\n(clear, rain=0\nvis>=1000m)",
    "L good / C bad\n(camera fog\nvis=100m only)",
    "L bad / C good\n(lidar fog\nvis=50m only)",
    "LC both bad\n(rain=130mm/hr +\nvis=50m, joint)",
]
quad_vals = [
    by_tag["fused_clean"]["mAP"],
    by_tag["fused_Lgood_Cbad_camera濃霧_vis100m"]["mAP"],
    by_tag["fused_Lbad_Cgood_lidar遮蔽_vis50m"]["mAP"],
    by_tag["fused_joint_extreme_超大豪雨+濃霧"]["mAP"],
]
quad_rel = [v / fused_clean * 100 for v in quad_vals]
colors = ["#2ca02c", "#ff7f0e", "#ff7f0e", "#d62728"]
bars = ax3.bar(quad_labels, quad_rel, color=colors)
ax3.axhline(50, color="gray", linestyle="--", linewidth=1)
for b, v, absmap in zip(bars, quad_rel, quad_vals):
    ax3.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%\n(mAP={absmap:.3f})", ha="center", fontsize=8)
ax3.set_ylabel("Fused BEVFusion mAP (% of clean)")
ax3.set_title("C. Fused BEVFusion model under the four L x C quality combinations")
ax3.set_ylim(0, 115)
ax3.grid(alpha=0.3, axis="y")

# --- Panel D: 2D scatter distribution (all sweep conditions) ---
ax4 = fig.add_subplot(gs[1, 1])
all_L_rel = L_rain_rel + L_vis_rel
all_C_rel = C_rain_rel + C_vis_rel
all_kind = ["rain"] * len(L_rain_rel) + ["fog"] * len(L_vis_rel)
for lrel, crel, kind in zip(all_L_rel, all_C_rel, all_kind):
    ax4.scatter(crel * 100, lrel * 100, color="#9467bd" if kind == "rain" else "#8c564b",
                marker="o" if kind == "rain" else "^", s=60, alpha=0.85,
                label=("rain sweep" if kind == "rain" and "rain sweep" not in ax4.get_legend_handles_labels()[1] else
                       ("fog sweep" if kind == "fog" and "fog sweep" not in ax4.get_legend_handles_labels()[1] else None)))
# mark fused quadrant extreme points as stars
fused_points = [
    (100, 100, "LC good"),
    (by_tag["fused_Lgood_Cbad_camera濃霧_vis100m"]["mAP"] / fused_clean * 100, None, "L good/C bad"),
    (None, by_tag["fused_Lbad_Cgood_lidar遮蔽_vis50m"]["mAP"] / fused_clean * 100, "L bad/C good"),
]
ax4.axhline(50, color="gray", linestyle="--", linewidth=1)
ax4.axvline(50, color="gray", linestyle="--", linewidth=1)
ax4.set_xlim(-5, 105)
ax4.set_ylim(-5, 105)
ax4.set_xlabel("Camera-only relative mAP (%)")
ax4.set_ylabel("LiDAR-only relative mAP (%)")
ax4.set_title("D. Modality-quality distribution across all tested conditions\n(quadrants: TR=LC good, TL=L good/C bad, BR=L bad/C good, BL=LC both bad)")
ax4.text(75, 95, "LC good", fontsize=9, color="gray", ha="center")
ax4.text(25, 95, "L good\nC bad", fontsize=9, color="gray", ha="center")
ax4.text(75, 8, "L bad\nC good", fontsize=9, color="gray", ha="center")
ax4.text(25, 8, "LC both\nbad", fontsize=9, color="gray", ha="center")
ax4.legend(fontsize=8, loc="center left")
ax4.grid(alpha=0.3)

fig.suptitle(
    "BEVFusion collapse-point analysis under CWA-quantified synthetic rain / fog\n"
    "(nuScenes-mini val, 81 samples; L/C = LiDAR-only / Camera-only standalone detectors used as sensor-quality probes)",
    fontsize=12,
)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig("weather_extremes_analysis.png", dpi=140)
print("saved weather_extremes_analysis.png")
