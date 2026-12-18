"""Model definitions for Push-T imitation policies."""

from __future__ import annotations

import abc
from typing import Literal, TypeAlias

import torch
from torch import nn


class BasePolicy(nn.Module, metaclass=abc.ABCMeta):
    """Base class for action chunking policies."""

    def __init__(self, state_dim: int, action_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    @abc.abstractmethod
    def compute_loss(
        self, state: torch.Tensor, action_chunk: torch.Tensor
    ) -> torch.Tensor:
        """Compute training loss for a batch."""

    @abc.abstractmethod
    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,  # only applicable for flow policy
    ) -> torch.Tensor:
        """Generate a chunk of actions with shape (batch, chunk_size, action_dim)."""


class MSEPolicy(BasePolicy):
    """Predicts action chunks with an MSE loss."""

    ### TODO: IMPLEMENT MSEPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)

        self.layers = nn.ModuleList()

        self.layers.append(nn.Linear(self.state_dim, hidden_dims[0]))
        self.layers.append(nn.ReLU())

        for i in range(len(hidden_dims) - 1):
            self.layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            self.layers.append(nn.ReLU())

        self.layers.append(
            nn.Linear(hidden_dims[-1], self.action_dim * self.chunk_size)
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)

        return x.view(-1, self.chunk_size, self.action_dim)

    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        
        total_sum = torch.nn.functional.mse_loss(self.forward(state) , action_chunk , reduction="sum")
        return total_sum / state.shape[0]

    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        return self.forward(state)

class FlowMatchingPolicy(BasePolicy):
    """Predicts action chunks with a flow matching loss."""

    ### TODO: IMPLEMENT FlowMatchingPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)

        self.layers = nn.ModuleList()
        
        self.layers.append(nn.Linear(self.state_dim + self.chunk_size * self.action_dim + 1, hidden_dims[0]))
        self.layers.append(nn.ReLU())

        for i in range(len(hidden_dims) - 1):
            self.layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            self.layers.append(nn.ReLU())

        self.layers.append(
            nn.Linear(hidden_dims[-1], self.action_dim * self.chunk_size)
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)

        return x.view(-1, self.chunk_size, self.action_dim)

    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:

        B = state.shape[0]

        tau_vector = torch.rand(B, 1, device=state.device) # uniform(0~1)
        tau_action = tau_vector.unsqueeze(-1)

        A_t_0 = torch.randn_like(action_chunk) # noise ~ N(0 , 1)
        A_t_tau = (tau_action * action_chunk + (1 - tau_action) * A_t_0).view(-1 , self.chunk_size * self.action_dim)

        vector_input = torch.concat([state , A_t_tau , tau_vector] , dim = -1)
        target = action_chunk - A_t_0
        total_sum = torch.nn.functional.mse_loss(self.forward(vector_input) , target , reduction="sum")

        return total_sum / B
    
    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        
        B = state.shape[0]
        A = torch.randn(size = (B, self.chunk_size * self.action_dim) , device = state.device) # noise
        tau = torch.zeros((B, 1) , device = state.device)
        n = num_steps

        for _ in range(num_steps):
            vector_input = torch.concat([state , A , tau] , dim = -1)
            A += (1 / n) * self.forward(vector_input).view(-1 , self.chunk_size * self.action_dim)
            tau += 1 / n

        return A.view(-1 , self.chunk_size , self.action_dim)


PolicyType: TypeAlias = Literal["mse", "flow"]


def build_policy(
    policy_type: PolicyType,
    *,
    state_dim: int,
    action_dim: int,
    chunk_size: int,
    hidden_dims: tuple[int, ...] = (128, 128),
) -> BasePolicy:
    if policy_type == "mse":
        return MSEPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    if policy_type == "flow":
        return FlowMatchingPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    raise ValueError(f"Unknown policy type: {policy_type}")
