"""Real-time camera/LiDAR reweighting controller for BEVFusion's ConvFuser.

This is a NEW component built for this analysis -- it is not part of the
original mit-han-lab bevfusion repo, and it is not baked into the checkpoint.
ConvFuser (mmdet3d/models/fusers/conv.py) has no built-in weighting; this
module externally scales its two input feature maps via a forward_pre_hook,
using a weight computed from a live visibility reading (or, optionally, from
the model's own camera-branch feature statistics -- see
`camera_weight_from_feature_health` below).

Calibration is grounded in three experiments already run and saved under
results/data/:

  1. weather_fused_joint.json -- fused model mAP vs. standalone LiDAR-only
     mAP, both sensors corrupted at the same visibility. Fusion wins down to
     ~100m and loses below the interpolated crossover at visibility ~= 69.5m.
  2. reweight_sweep.json -- sweeping camera_weight in [0, 1] at fixed
     lidar_weight=1 at visibility=100m and 50m. The best weight at BOTH
     points was ~0.5, not 0: driving camera_weight to 0 or near-0 performs
     *worse* than 0.5, because ConvFuser's BatchNorm was calibrated on
     weight=1.0 camera inputs and mishandles a near-zero input distribution.
     -> conclusion: 0.5 is used as a floor, not 0.
  3. fuser_feature_probe.json -- camera-branch BEV feature std stays within
     ~2-7% of its clean value out to visibility=200m (CWA's official dense-
     fog boundary), then collapses to ~49% of clean at 100m and ~25% at 50m.
     -> visibility=200m is used as the "still fully healthy" upper anchor.

Rain is deliberately NOT used to adjust the weight: across the full CWA rain
range (0-130mm/hr) the fused model never lost to standalone LiDAR-only (see
weather_fused_joint.json, fusedboth_rain_* entries) -- there is no evidence
in the data that rain alone should move the camera weight, so this
controller leaves rain_rate unused for now rather than inventing an
untested adjustment.
"""
import math

# Calibration anchors (see module docstring for source).
VIS_HEALTHY_M = 200.0   # CWA dense-fog boundary; camera feature ~unperturbed here -> weight 1.0
VIS_FLOOR_M = 50.0      # worst tested point; empirical best weight was 0.5, not 0 -> weight floor
CAMERA_WEIGHT_FLOOR = 0.5
CAMERA_WEIGHT_MAX = 1.0


def visibility_to_camera_weight(visibility_m: float) -> float:
    """Map a live visibility reading (meters) to a camera-branch weight in
    [CAMERA_WEIGHT_FLOOR, CAMERA_WEIGHT_MAX], via log-linear interpolation
    between the two calibrated anchors (200m -> 1.0, 50m -> 0.5). Clamped
    outside that range -- values below 50m are extrapolated at the floor,
    since we have no reweighting data below 50m to justify going lower.
    """
    if visibility_m is None or visibility_m >= VIS_HEALTHY_M:
        return CAMERA_WEIGHT_MAX
    if visibility_m <= VIS_FLOOR_M:
        return CAMERA_WEIGHT_FLOOR

    log_v = math.log10(visibility_m)
    log_hi = math.log10(VIS_HEALTHY_M)
    log_lo = math.log10(VIS_FLOOR_M)
    frac = (log_v - log_lo) / (log_hi - log_lo)  # 0 at floor, 1 at healthy
    return CAMERA_WEIGHT_FLOOR + (CAMERA_WEIGHT_MAX - CAMERA_WEIGHT_FLOOR) * frac


def camera_weight_from_feature_health(std_ratio: float) -> float:
    """Alternative, sensor-free calibration: drive the weight directly from
    the camera branch's *own* live feature health ratio
    (std_now / std_on_clean_data), instead of an external visibility feed.
    Uses the same [0.5, 1.0] floor/ceiling as visibility_to_camera_weight.
    Requires computing std_now via the same forward_pre_hook used in
    tools/probe_fuser_features.py, at zero extra sensor dependency.
    """
    return CAMERA_WEIGHT_FLOOR + (CAMERA_WEIGHT_MAX - CAMERA_WEIGHT_FLOOR) * max(0.0, min(1.0, std_ratio))


class DynamicReweightHook:
    """Stateful forward_pre_hook for model.fuser. Call set_visibility(v)
    whenever a new live reading arrives (e.g. from a CWA feed, an onboard
    visibility sensor, or camera_weight_from_feature_health); the next
    forward pass will use the corresponding weight automatically.
    """

    def __init__(self, initial_visibility_m: float = None):
        self.camera_weight = visibility_to_camera_weight(initial_visibility_m)
        self.lidar_weight = 1.0
        self.last_visibility_m = initial_visibility_m

    def set_visibility(self, visibility_m: float):
        self.last_visibility_m = visibility_m
        self.camera_weight = visibility_to_camera_weight(visibility_m)

    def set_weights_directly(self, camera_weight: float, lidar_weight: float = 1.0):
        """Escape hatch for camera_weight_from_feature_health() or manual override."""
        self.camera_weight = camera_weight
        self.lidar_weight = lidar_weight

    def __call__(self, module, inputs):
        feats = inputs[0]
        cam, lid = feats[0], feats[1]
        return ([cam * self.camera_weight, lid * self.lidar_weight],)


if __name__ == "__main__":
    # sanity table: reproduces the two empirically-tested anchor points plus
    # the CWA visibility categories in between, no GPU / dataset required
    print(f"{'visibility(m)':>14} {'CWA category':>22} {'camera_weight':>14}")
    for v, label in [
        (10000, "clear"), (3000, "mist"), (1000, "mist boundary"),
        (500, "fog"), (200, "dense fog boundary (CWA)"),
        (100, "dense fog"), (70, "~measured crossover"), (50, "extreme dense fog"),
    ]:
        print(f"{v:>14} {label:>22} {visibility_to_camera_weight(v):>14.3f}")
