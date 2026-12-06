"""Optional sensor geometry, normalization and conditioning settings."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PerceptionSensorCfg:
    depth_shape: tuple[int, int] = (40, 40)
    depth_channels: int = 2
    depth_clip_m: float = 2.0
    clean_depth_clip_m: float = 8.0
    height_scan_size: tuple[float, float] = (2.0, 0.8)
    height_scan_resolution: float = 0.1
    height_scan_shape: tuple[int, int] = (21, 9)
    height_scan_clip_m: float = 1.0
    latent_dim: int = 64
    invalid_depth: float = -1.0

    @property
    def height_scan_dim(self) -> int:
        return self.height_scan_shape[0] * self.height_scan_shape[1]


DEFAULT_SENSOR_CFG = PerceptionSensorCfg()


@dataclass(frozen=True)
class PerceptionCfg:
    perception: bool
    perception_arch: str
    perception_latent_dim: int
    critic_perception: bool
    height_scan_dim: int
    height_scan_size: tuple[float, float]
    height_scan_resolution: float
    height_scan_frame: str
    perception_height_weight: float
    perception_depth_weight: float
    perception_decoder_physics_ratio: float | None
    perception_latent_weight: float
    perception_reconstruction_weight: float
    perception_predicted_scan_weight: float
