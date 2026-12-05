"""Evaluation-only specialization of the original ManagerBased G1 environment."""

from isaaclab.managers import TerminationManager
from isaaclab.utils.configclass import configclass

from supermimic.envs.configs.tracking import TrackingEnvCfg
from supermimic.envs.manager_based import SuperMimicRLEnv
from supermimic.evaluation.profiles import configure_evaluation


@configclass
class TrackingEvaluationEnvCfg(TrackingEnvCfg):
    evaluation_profile: str = "strict"
    evaluation_clip_steps: int = 1
    evaluation_execution: str = "grouped"
    verify_state_cache: bool = False


class TrackingEvaluationEnv(SuperMimicRLEnv):
    def __init__(self, cfg, **kwargs):
        configure_evaluation(cfg, cfg.evaluation_profile, longest_clip_steps=cfg.evaluation_clip_steps)
        if cfg.evaluation_execution != "grouped":
            raise ValueError("Actuator execution supports only grouped")
        super().__init__(cfg, **kwargs)

    def state(self):
        # Native evaluation suppresses autoresets, so physics does not change
        # between the post-step snapshot and observation-manager reads. Never
        # reuse it outside step: explicit resets must see the newly written pose.
        if self._stepping and self._post_state is not None:
            if self.cfg.verify_state_cache:
                import torch

                for cached, fresh in zip(self._post_state, super().state(), strict=True):
                    torch.testing.assert_close(cached, fresh, rtol=0, atol=0)
                self.verified_state_reads = getattr(self, "verified_state_reads", 0) + 1
            return self._post_state
        return super().state()

    @property
    def evaluation_profile(self):
        return self.cfg.evaluation_profile

    def load_managers(self):
        super().load_managers()
        if self.cfg.evaluation_profile == "full_clean":
            # An empty native manager disables BOTH termination and truncation.
            # Do not just ignore done flags after the simulator has autoreset.
            self.cfg.terminations = {}
            self.termination_manager = TerminationManager({}, self)
