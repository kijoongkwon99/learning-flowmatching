import torch
import torch.nn as nn
from torch.nn import Module
from jaxtyping import Float
from torch import Tensor, nn
# import torch.nn.functional as F

class Mlp(Module):
    def __init__(self, dim: int = 2, time_dim: int = 1, hidden_dim: int = 64) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(dim + time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(
        self,
        x_t: Float[Tensor, "batch dim"],
        t: Float[Tensor, "batch time_dim"],
    ) -> Float[Tensor, "batch dim"]:
        x = torch.cat([x_t, t], dim=1)
        instantaneous_velocity = self.backbone(x)

        return instantaneous_velocity

        
class MeanFlowMlp(Module):
    def __init__(self, dim: int = 2, time_dim: int = 2, hidden_dim: int = 512) -> None:
        super().__init__()

        self.backbone = nn.Sequential(
            nn.Linear(dim + time_dim, hidden_dim),  # x_t + t + r
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(
        self,
        x_t: Float[Tensor, "batch dim"],
        t: Float[Tensor, "batch"],
        r: Float[Tensor, "batch"],
    ) -> Float[Tensor, "batch dim"]:
        while t.ndim < x_t.ndim:
            t = t.unsqueeze(-1)
        while r.ndim < x_t.ndim:
            r = r.unsqueeze(-1)

        x = torch.cat([x_t, t, r], dim=1)
        average_velocity = self.backbone(x)

        return average_velocity



class ImprovedMeanFlowMlp(Module):
    """
    Return : not only average velocity, but also instantaneous velocity
    """
    def __init__(self, dim: int = 2, time_dim: int =2, hidden_dim: int = 512) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(dim + time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            #nn.Linear(hidden_dim, dim),
        )
        self.u_head = nn.Linear(hidden_dim, dim)
        self.v_head = nn.Linear(hidden_dim, dim)

    def forward(
        self,
        z: Float[Tensor, "batch dim"],
        t: Float[Tensor, "batch"],
        r: Float[Tensor, "batch"],
    ) -> Float[Tensor, "batch dim"]:
        x = torch.cat([z, t[:, None], r[:, None]], dim=1)
        
        hidden = self.backbone(x)
        average_velocity = self.u_head(hidden)   # u
        instantaneous_velocity = self.v_head(hidden)  # v

        return average_velocity, instantaneous_velocity


