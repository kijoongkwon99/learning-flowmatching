import torch
import torch.nn.functional as F 
from torch import nn, Tensor

class VanillaCFM(nn.Module):
        """
        Vanilla Conditional Flow Matching Objective.

        Convention:
            x_0 : noise
            x_1 : data

        Path:
            x_t = (1 - t) * x_0 + t * x_1

        Target instantanenous velocity:
            v_t = x_1 - x_0
        """
        def __init__(self, sigma_min: float = 0.0):
            super().__init__()
            self.sigma_min = sigma_min

        def sample_time(self, batch_size: int, device: torch.device) -> Tensor:
            return torch.rand(batch_size, 1, device=device)

        def sample_noise_like(self, x_1: Tensor) -> Tensor:
            if self.sigma_min == 0.0:
                return torch.randn_like(x_1)
            return self.sigma_min * torch.randn_like(x_1)

        def sample_path(self, x_1: Tensor):
            device = x_1.device
            batch_size = x_1.shape[0]

            x_0 = self.sample_noise_like(x_1)
            t = self.sample_time(batch_size, device)

            while t.ndim < x_1.ndim:
                t = t.unsqueeze(-1)

            x_t = (1.0 - t) * x_0 + t * x_1
            target_instantaneous_velocity = x_1 - x_0

            return x_0, x_1, t, x_t, target_instantaneous_velocity

        def forward(
            self,
            model:nn.Module,
            x_1: Tensor,
            **model_extras,
        ):
            x_0, x_1, t, x_t, target_instantaneous_velocity = self.sample_path(x_1)
            pred_instantaneous_velocity = model(x_t, t, **model_extras)
            loss = F.mse_loss(pred_instantaneous_velocity, target_instantaneous_velocity)

            return {
                "loss": loss,
                "x_0": x_0,
                "x_1": x_1,
                "t": t,
                "x_t": x_t,
                "v_t": target_instantaneous_velocity,
                "pred": pred_instantaneous_velocity,
            }

