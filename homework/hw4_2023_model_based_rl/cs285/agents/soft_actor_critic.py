# Adapter: run the 2026 HW3 SAC agent (cs285/agents/hw3_2026_sac) inside HW4 MBPO.
import sys
import types

import numpy as np
import torch

import cs285.infrastructure.pytorch_util as ptu


def _import_hw3_sac_module():
    """Import the 2026 SAC module with `infrastructure.pytorch_util` mapped to HW4's ptu."""
    names = ("infrastructure", "infrastructure.pytorch_util")
    saved = {k: sys.modules.get(k) for k in names}
    alias = types.ModuleType("infrastructure")
    alias.__path__ = []
    alias.pytorch_util = ptu  # type: ignore[attr-defined]
    sys.modules["infrastructure"] = alias
    sys.modules["infrastructure.pytorch_util"] = ptu
    try:
        from cs285.agents.hw3_2026_sac import sac_agent as module
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    assert module.ptu is ptu
    return module


_hw3_sac = _import_hw3_sac_module()


class SoftActorCritic(_hw3_sac.SoftActorCritic):
    def __init__(self, observation_shape, action_dim, actor_gradient_type: str = "reparametrize",
                 num_actor_samples: int = 1, **kwargs):
        if actor_gradient_type != "reparametrize":
            raise ValueError(f"unsupported actor_gradient_type={actor_gradient_type!r}")
        if num_actor_samples != 1:
            raise ValueError(f"unsupported num_actor_samples={num_actor_samples}")
        super().__init__(observation_shape, action_dim, **kwargs)
        param_device = next(self.actor.parameters()).device
        assert param_device == torch.device(ptu.device), (param_device, ptu.device)

    def update(self, observations, actions, rewards, next_observations, dones, step: int):
        def to_tensor(x):
            return ptu.from_numpy(x) if isinstance(x, np.ndarray) else x

        return super().update(to_tensor(observations), to_tensor(actions), to_tensor(rewards),
                              to_tensor(next_observations), to_tensor(dones), step)
