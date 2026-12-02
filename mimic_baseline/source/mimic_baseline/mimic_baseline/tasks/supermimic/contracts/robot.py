"""Ordered morphology and strict name bindings; resolved once at initialization."""
from dataclasses import dataclass


def named_indices(source, selected):
    source, selected = tuple(source), tuple(selected)
    if len(set(source)) != len(source) or len(set(selected)) != len(selected):
        raise ValueError('Duplicate names in robot binding')
    missing = set(selected) - set(source)
    if missing:
        raise ValueError(f'Missing names in robot binding: {sorted(missing)}')
    lookup = {name: index for index, name in enumerate(source)}
    return tuple(lookup[name] for name in selected)


@dataclass(frozen=True)
class RobotSpec:
    robot_id: str
    joint_names: tuple[str, ...]
    action_joint_names: tuple[str, ...]
    root_body_name: str
    tracked_body_names: tuple[str, ...]
    # Non-policy coordinates require explicit fixed servo targets. Passive
    # coordinates must be supplied by the dataset; they are never zero-filled.
    fixed_joint_positions: tuple[tuple[str, float], ...] = ()
    recovery_anchor: str | None = None
    recovery_feet: tuple[str, ...] = ()
    recovery_hands: tuple[str, ...] = ()
    recovery_required_bodies: tuple[str, ...] = ()
    version: int = 1

    def __post_init__(self):
        import math
        for field in ('joint_names', 'action_joint_names', 'tracked_body_names',
                      'recovery_feet', 'recovery_hands', 'recovery_required_bodies'):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        object.__setattr__(self, 'fixed_joint_positions', tuple(tuple(x) for x in self.fixed_joint_positions))
        if any(not math.isfinite(value) for _, value in self.fixed_joint_positions):
            raise ValueError('Fixed servo positions must be finite')
        if not self.robot_id or not self.joint_names or not self.action_joint_names:
            raise ValueError('Robot identity, joints and actions must be nonempty')
        named_indices(self.joint_names, self.action_joint_names)
        named_indices(self.tracked_body_names, (self.root_body_name,))
        fixed = tuple(name for name, _ in self.fixed_joint_positions)
        named_indices(self.joint_names, fixed)
        if set(fixed) & set(self.action_joint_names):
            raise ValueError('Fixed servos cannot also be policy-controlled')
        if self.recovery_anchor is not None:
            named_indices(self.tracked_body_names, (self.recovery_anchor,))
            named_indices(self.tracked_body_names, self.recovery_feet)
            named_indices(self.tracked_body_names, self.recovery_hands)
            if len(self.recovery_feet) != 2 or len(self.recovery_hands) != 2:
                raise ValueError('Humanoid recovery requires two feet and two hands')

    @property
    def action_indices(self):
        return named_indices(self.joint_names, self.action_joint_names)

    def recovery_indices(self):
        if self.recovery_anchor is None:
            raise ValueError(f'{self.robot_id} has no humanoid recovery roles')
        return (self.tracked_body_names.index(self.recovery_anchor),
                named_indices(self.tracked_body_names, self.recovery_feet),
                named_indices(self.tracked_body_names, self.recovery_hands))

    def signature(self):
        from dataclasses import asdict
        import json
        # JSON-native lists also compare identically after serialization.
        return json.loads(json.dumps(asdict(self), sort_keys=True))
