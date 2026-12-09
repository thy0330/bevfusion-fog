"""Synthetic adverse-weather corruption for nuScenes camera+LiDAR data,
parameterized directly by physical quantities so severity can be driven by
Taiwan Central Weather Administration (中央氣象署, CWA) official rainfall /
visibility standards:

  Rainfall (CWA 豪(大)雨特報, https://www.cwa.gov.tw/V8/C/P/Warning/W26.html):
    大雨   24hr >= 80mm  or 1hr >= 40mm
    豪雨   24hr >= 200mm or 3hr >= 100mm
    大豪雨 24hr >= 350mm or 3hr >= 200mm
    超大豪雨 24hr >= 500mm

  Visibility / fog (CWA 濃霧特報, https://www.cwa.gov.tw/V8/C/P/Warning/W27.html):
    輕霧/靄  visibility > 1000m
    霧      200m <= visibility < 1000m
    濃霧    visibility < 200m

The LiDAR corruption model follows the attenuation + backscatter +
range-dependent detection-loss structure used in fog/rain LiDAR simulation
literature (Hahner et al., CVPR 2021 for fog; LISA-style range-dependent
dropout for rain), simplified for a demo rather than a validated physical
replica. The camera model uses the Koschmieder atmospheric scattering law
for fog (extinction coefficient beta derived from visibility via the
standard meteorological relation beta = -ln(epsilon)/V, epsilon=0.02) and a
procedural streak overlay + contrast drop for rain.
"""
import numpy as np
from PIL import Image

from mmdet.datasets.builder import PIPELINES

# Koschmieder / International Visibility Code constant (2% contrast threshold)
_VIS_EPSILON = 0.02


def visibility_to_beta(visibility_m):
    """Meteorological visibility (m) -> atmospheric extinction coefficient (1/m)."""
    return -np.log(_VIS_EPSILON) / max(visibility_m, 1.0)


def _simulate_lidar_fog(tensor_np, rng, beta, backscatter_ratio):
    xyz = tensor_np[:, :3]
    intensity = tensor_np[:, 3].copy()
    r = np.linalg.norm(xyz, axis=1)
    r_safe = np.maximum(r, 1e-3)

    atten_intensity = intensity * np.exp(-2.0 * beta * r_safe)

    fog_range = rng.exponential(scale=1.0 / (2.0 * beta), size=r.shape[0])
    is_fog_point = (fog_range < r) & (rng.random(r.shape[0]) < backscatter_ratio)

    scale = np.where(is_fog_point, fog_range / r_safe, 1.0)
    out = tensor_np.copy()
    out[:, :3] = xyz * scale[:, None]
    out[:, 3] = np.where(is_fog_point, intensity * 0.05, atten_intensity)

    detect_prob = np.clip(np.exp(-beta * r_safe * 0.5), 0.02, 1.0)
    keep = rng.random(r.shape[0]) < detect_prob
    return out[keep]


def _simulate_lidar_rain(tensor_np, rng, rain_rate):
    xyz = tensor_np[:, :3]
    intensity = tensor_np[:, 3].copy()
    r = np.linalg.norm(xyz, axis=1)
    r_safe = np.maximum(r, 1e-3)

    k = 0.01 * (rain_rate ** 0.6)
    drop_prob = 1.0 - np.exp(-k * r_safe / 30.0)
    keep = rng.random(r.shape[0]) > drop_prob

    jitter_std = 0.02 + 0.002 * rain_rate / 25.0
    jitter = rng.normal(0, jitter_std, size=xyz.shape)
    out = tensor_np.copy()
    out[:, :3] = xyz + jitter
    out[:, 3] = intensity * np.exp(-0.01 * (rain_rate / 25.0) * r_safe / 30.0)
    return out[keep]


def _simulate_camera_fog(img_arr, beta, airlight=220.0):
    h, w = img_arr.shape[:2]
    depth_col = np.linspace(1.0, 0.05, h, dtype=np.float32).reshape(h, 1) * 80.0
    depth_map = np.tile(depth_col, (1, w))
    transmission = np.exp(-beta * depth_map)[..., None]
    fog_color = np.array([1.0, 1.0, 1.0], dtype=np.float32) * airlight
    out = img_arr.astype(np.float32) * transmission + fog_color * (1.0 - transmission)
    return np.clip(out, 0, 255).astype(np.uint8)


def _draw_line(canvas, x0, y0, x1, y1):
    h, w = canvas.shape
    n = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.linspace(x0, x1, n).astype(int)
    ys = np.linspace(y0, y1, n).astype(int)
    valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    canvas[ys[valid], xs[valid]] = 1.0


def _simulate_camera_rain(img_arr, rng, rain_rate):
    h, w = img_arr.shape[:2]
    n_streaks = int(600 * rain_rate / 25.0)
    rain_layer = np.zeros((h, w), dtype=np.float32)
    xs0 = rng.integers(0, w, size=n_streaks)
    ys0 = rng.integers(0, h, size=n_streaks)
    lengths = rng.integers(10, 25, size=n_streaks)
    angles = rng.uniform(-0.3, 0.3, size=n_streaks)
    for x0, y0, length, angle in zip(xs0, ys0, lengths, angles):
        x1 = int(x0 + length * np.sin(angle))
        y1 = int(y0 + length * np.cos(angle))
        _draw_line(rain_layer, x0, y0, x1, y1)
    rain_layer = np.clip(rain_layer, 0, 1)
    out = img_arr.astype(np.float32) * (1 - 0.4 * rain_layer[..., None]) + 255 * 0.6 * rain_layer[..., None]
    contrast_drop = np.clip(1.0 - 0.003 * rain_rate, 0.5, 1.0)
    out = out * contrast_drop + 8
    return np.clip(out, 0, 255).astype(np.uint8)


@PIPELINES.register_module()
class WeatherSimulation:
    """Synthetic fog/rain corruption driven by physical parameters.

    Args:
        rain_rate: rainfall intensity in mm/hr (CWA rainfall standard). 0 or
            None disables the rain model.
        visibility: meteorological horizontal visibility in meters (CWA fog
            standard). None (or >= 10000) disables the fog model.
        apply_to: 'both' | 'lidar' | 'camera' -- which modality the
            corruption is applied to, so LiDAR-only / camera-only models can
            be swept independently of the other sensor.
        seed: RNG seed for reproducibility.
    """

    def __init__(self, rain_rate=0.0, visibility=None, apply_to="both", seed=None):
        assert apply_to in ("both", "lidar", "camera")
        self.rain_rate = rain_rate or 0.0
        self.visibility = visibility
        self.beta = visibility_to_beta(visibility) if visibility is not None else None
        self.apply_to = apply_to
        self.seed = seed

    def __call__(self, data):
        rng = np.random.default_rng(self.seed)
        do_lidar = self.apply_to in ("both", "lidar")
        do_camera = self.apply_to in ("both", "camera")

        if do_lidar and "points" in data and data["points"] is not None:
            points = data["points"]
            pts_np = points.tensor.numpy()
            if self.beta is not None:
                pts_np = _simulate_lidar_fog(pts_np, rng, self.beta, backscatter_ratio=0.10)
            if self.rain_rate > 0:
                pts_np = _simulate_lidar_rain(pts_np, rng, self.rain_rate)
            points.tensor = points.tensor.new_tensor(pts_np)
            data["points"] = points

        if do_camera and data.get("img") is not None:
            new_imgs = []
            for img in data["img"]:
                arr = np.array(img.convert("RGB"))
                if self.beta is not None:
                    arr = _simulate_camera_fog(arr, self.beta)
                if self.rain_rate > 0:
                    arr = _simulate_camera_rain(arr, rng, self.rain_rate)
                new_imgs.append(Image.fromarray(arr))
            data["img"] = new_imgs

        return data

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(rain_rate={self.rain_rate}, "
            f"visibility={self.visibility}, apply_to={self.apply_to})"
        )
