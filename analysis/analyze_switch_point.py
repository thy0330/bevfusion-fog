import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("weather_extremes.json") as f:
    solo = json.load(f)
with open("weather_fused_joint.json") as f:
    fused = json.load(f)

solo_by_tag = {r["tag"]: r for r in solo}
fused_by_tag = {r["tag"]: r for r in fused}

rain_L = sorted([r for r in solo if r["tag"].startswith("rain_L_")], key=lambda r: r["rain_rate"])
rain_C = sorted([r for r in solo if r["tag"].startswith("rain_C_")], key=lambda r: r["rain_rate"])
vis_L = sorted([r for r in solo if r["tag"].startswith("vis_L_")], key=lambda r: r["visibility"])
vis_C = sorted([r for r in solo if r["tag"].startswith("vis_C_")], key=lambda r: r["visibility"])
rain_F = sorted([r for r in fused if r["tag"].startswith("fusedboth_rain_")], key=lambda r: r["rain_rate"])
vis_F = sorted([r for r in fused if r["tag"].startswith("fusedboth_vis_")], key=lambda r: r["visibility"])

assert len(rain_L) == len(rain_C) == len(rain_F) == 7, (len(rain_L), len(rain_C), len(rain_F))
assert len(vis_L) == len(vis_C) == len(vis_F) == 7, (len(vis_L), len(vis_C), len(vis_F))

rain_x = [r["rain_rate"] for r in rain_F]
rain_L_map = [r["mAP"] for r in rain_L]
rain_C_map = [r["mAP"] for r in rain_C]
rain_F_map = [r["mAP"] for r in rain_F]
rain_best_single = [max(l, c) for l, c in zip(rain_L_map, rain_C_map)]
rain_best_which = ["LiDAR" if l >= c else "Camera" for l, c in zip(rain_L_map, rain_C_map)]

vis_x = [r["visibility"] for r in vis_F]
vis_L_map = [r["mAP"] for r in vis_L]
vis_C_map = [r["mAP"] for r in vis_C]
vis_F_map = [r["mAP"] for r in vis_F]
vis_best_single = [max(l, c) for l, c in zip(vis_L_map, vis_C_map)]
vis_best_which = ["LiDAR" if l >= c else "Camera" for l, c in zip(vis_L_map, vis_C_map)]

print("=== RAIN axis: fused(both-corrupted) vs best single-modality ===")
for x, f, s, w in zip(rain_x, rain_F_map, rain_best_single, rain_best_which):
    flag = "  <-- SWITCH (single beats fused)" if s > f else ""
    print(f"  rain={x:6.1f} mm/hr   fused={f:.4f}   best_single={s:.4f} ({w}){flag}")

print("\n=== VISIBILITY axis: fused(both-corrupted) vs best single-modality ===")
for x, f, s, w in zip(vis_x, vis_F_map, vis_best_single, vis_best_which):
    flag = "  <-- SWITCH (single beats fused)" if s > f else ""
    print(f"  vis={x:7.1f} m       fused={f:.4f}   best_single={s:.4f} ({w}){flag}")


def find_crossover(xs, fused_vals, single_vals):
    """Return x where single_vals crosses above fused_vals (first occurrence), interpolated."""
    diff = [s - f for s, f in zip(single_vals, fused_vals)]
    for i in range(1, len(xs)):
        if diff[i - 1] <= 0 < diff[i]:
            frac = (0 - diff[i - 1]) / (diff[i] - diff[i - 1])
            return xs[i - 1] + frac * (xs[i] - xs[i - 1])
    if diff[-1] > 0:
        return f">= {xs[-1]} (already crossed at first/only tested extreme)"
    return None


rain_crossover = find_crossover(rain_x, rain_F_map, rain_best_single)
# visibility: severity increases as visibility decreases, so reverse for crossover search
vis_x_rev = list(reversed(vis_x))
vis_F_rev = list(reversed(vis_F_map))
vis_best_rev = list(reversed(vis_best_single))
vis_crossover = find_crossover(vis_x_rev, vis_F_rev, vis_best_rev)

print(f"\nRain crossover (fused stops being best): {rain_crossover}")
print(f"Visibility crossover (fused stops being best): {vis_crossover}")

summary = {
    "rain_axis": [
        {"rain_rate": x, "fused_mAP": f, "best_single_mAP": s, "best_single_modality": w}
        for x, f, s, w in zip(rain_x, rain_F_map, rain_best_single, rain_best_which)
    ],
    "visibility_axis": [
        {"visibility_m": x, "fused_mAP": f, "best_single_mAP": s, "best_single_modality": w}
        for x, f, s, w in zip(vis_x, vis_F_map, vis_best_single, vis_best_which)
    ],
    "rain_switch_threshold_mmhr": rain_crossover,
    "visibility_switch_threshold_m": vis_crossover,
}
with open("switch_point_summary.json", "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

# ---------------- plot ----------------
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

ax = axes[0]
ax.plot(rain_x, rain_F_map, "D-", color="#2ca02c", label="Fused BEVFusion (both sensors corrupted)", linewidth=2)
ax.plot(rain_x, rain_L_map, "o--", color="#1f77b4", label="LiDAR-only", alpha=0.7)
ax.plot(rain_x, rain_C_map, "s--", color="#d62728", label="Camera-only", alpha=0.7)
ax.plot(rain_x, rain_best_single, "k:", label="Best single-modality (envelope)", linewidth=1.5)
labels = ["0\nclear", "5\nlight", "15\nmoderate", "40\nheavy(CWA)", "60\ntorrential(CWA)", "90\next.torr(CWA)", "130\nsuper torr(CWA)"]
ax.set_xticks(rain_x)
ax.set_xticklabels(labels, fontsize=8)
ax.set_xlabel("Rain rate (mm/hr) -- CWA categories")
ax.set_ylabel("mAP")
ax.set_title("Rain axis: fusion vs. best single-modality\n(both sensors corrupted together)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(vis_x, vis_F_map, "D-", color="#2ca02c", label="Fused BEVFusion (both sensors corrupted)", linewidth=2)
ax.plot(vis_x, vis_L_map, "o--", color="#1f77b4", label="LiDAR-only", alpha=0.7)
ax.plot(vis_x, vis_C_map, "s--", color="#d62728", label="Camera-only", alpha=0.7)
ax.plot(vis_x, vis_best_single, "k:", label="Best single-modality (envelope)", linewidth=1.5)
ax.set_xscale("log")
ax.invert_xaxis()
vis_labels = ["10000\nclear", "3000\nmist", "1000\nmist bnd", "500\nfog", "200\ndense fog bnd(CWA)", "100\ndense fog", "50\next.dense fog"]
ax.set_xticks(vis_x)
ax.set_xticklabels(vis_labels, fontsize=8)
ax.set_xlabel("Visibility (m, log, worse -->) -- CWA categories")
ax.set_ylabel("mAP")
ax.set_title("Visibility axis: fusion vs. best single-modality\n(both sensors corrupted together)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

fig.suptitle("Does fusion ever get beaten by just using the better single sensor?\n(nuScenes-mini val, 81 samples; both L and C corrupted at the SAME severity, unlike the earlier one-sensor-only test)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig("switch_point_analysis.png", dpi=140)
print("saved switch_point_analysis.png")
