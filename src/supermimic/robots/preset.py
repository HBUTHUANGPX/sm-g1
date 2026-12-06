"""Explicit, lazy robot presets. New robots register factories, not branches.

Factories receive the environment configuration and must return an immutable
RobotSpec, or (native ArticulationCfg, action-order scales), respectively.
"""

from dataclasses import dataclass
from importlib import import_module

from supermimic.contracts.layouts import TrackingTaskSpec
from supermimic.math.kinematics_execution import BatchedKinematics, BoundedKinematics, LeanKinematics, RobotKinematics


def _resolve(path):
    module, name = path.split(":")
    return getattr(import_module(module), name)


@dataclass(frozen=True)
class RobotPreset:
    spec_factory: str
    asset_factory: str
    data_factory: str | None = None
    validation_factory: str | None = None
    resources_factory: str | None = None
    catalog_factory: str | None = None
    default_actuator_type: str = "delayed_pd"

    def validation_options(self):
        return _resolve(self.validation_factory)() if self.validation_factory else {}

    def resources(self, data_root):
        if self.resources_factory is None:
            raise ValueError("This robot requires explicit normalized NPZ/YAML motion, URDF and USD paths")
        return _resolve(self.resources_factory)(data_root)

    def catalog(self, data_root, spec):
        if self.catalog_factory is None:
            raise ValueError("Evaluation requires explicit normalized motion")
        return _resolve(self.catalog_factory)(data_root, spec)

    def prepare_data(self, args):
        if self.data_factory is None:
            raise ValueError("This robot requires explicit normalized NPZ/YAML motions and asset paths")
        return _resolve(self.data_factory)(args)


    def specification(self, cfg=None):
        return _resolve(self.spec_factory)(cfg)

    def asset(self, cfg):
        return _resolve(self.asset_factory)(cfg)

    def kinematics(self, urdf, device, *, cfg=None, execution="reference", chunk_size=4096):

        types = dict(
            reference=RobotKinematics, batched=BatchedKinematics, lean=LeanKinematics, bounded=BoundedKinematics
        )
        if execution not in types:
            raise ValueError(f"Unknown kinematics execution: {execution}")

        spec, layout = TrackingTaskSpec(
            getattr(cfg, "goal_joint_names", None), getattr(cfg, "tracked_body_names", None)
        ).bind(self.specification(cfg))
        kwargs = dict(spec=spec)
        if execution == "bounded":
            kwargs["chunk_size"] = chunk_size
        kin = types[execution](urdf, device, **kwargs)
        kin.layout = layout
        return kin


