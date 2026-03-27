import torch
import torch.nn.functional as F 
from torch import nn, Tensor
from functools import partial

class MeanFlow(nn.Module):
    """
    MeanFlow-style objective.

    Convention:
        x_0 : noise
        x_1 : data
    """
    def __init__(self, sigma_min: float = 0.0, flow_ratio: float = 0.75, time_dist: tuple = ("uniform",), jvp_api: str = "funtorch"):
        super().__init__()
        self.sigma_min = sigma_min
        self.flow_ratio = flow_ratio
        self.time_dist = time_dist
        self.jvp_api = jvp_api

        if jvp_api == 'funtorch':
            self.jvp_fn = torch.func.jvp 
            self.create_graph = False
        elif jvp_api == 'autograd':
            self.jvp_fn = torch.autograd.functional.jvp
            self.create_graph = True

    def stopgrad(self,x):
        return x.detach()   

    def sample_noise_like(self, x_1: Tensor) -> Tensor:
        if self.sigma_min == 0.0:
            return torch.randn_like(x_1)
        return self.sigma_min * torch.randn_like(x_1)

    def sample_t_r(self, batch_size: int, device: torch.device) -> tuple[Tensor, Tensor]:
        if self.time_dist[0] == "uniform":
            samples = torch.rand(batch_size, 2, device=device)
        elif self.time_dist[0] == "lognorm":
            mu, sigma = self.time_dist[-2], self.time_dist[-1]
            normal_samples = torch.randn(batch_size, 2, device=device) * sigma + mu
            samples = torch.sigmoid(normal_samples)
        else:
            raise ValueError(f"Unknown time distribution: {self.time_dist[0]}")

        # enforce t < r
        t = torch.minimum(samples[:, 0], samples[:, 1]) # 둘중 작은거
        r = torch.maximum(samples[:, 0], samples[:, 1]) # 둘중 큰거

        if self.flow_ratio > 0.0:
            num_selected = int(self.flow_ratio * batch_size)
            if num_selected > 0 :
                indices = torch.randperm(batch_size, device=device)[:num_selected]
                r[indices] = t[indices] 

        t = t.unsqueeze(1)  # [B, 1]
        r = r.unsqueeze(1)  # [B, 1]
        # print(f"t.shape = {t.shape}")
        # print(f"r.shape = {r.shape}")
        return t, r

    def sample_path(self, x_1: Tensor):
        device = x_1.device
        batch_size = x_1.shape[0]

        x_0 = self.sample_noise_like(x_1)
        t, r = self.sample_t_r(batch_size, device) # [B, 1]

        t_b = t
        r_b = r
        while t_b.ndim < x_1.ndim:
            t_b = t_b.unsqueeze(-1)
            r_b = r_b.unsqueeze(-1)

        x_t = (1.0 - t_b) * x_0 + t_b * x_1
        instantaneous_velocity = x_1 - x_0

        return x_0, x_1, t, r, x_t, instantaneous_velocity

    def forward(self, model:nn.Module, x_1: Tensor, **model_extras):
        x_0, x_1, t, r, x_t, instantaneous_velocity = self.sample_path(x_1)

        model_partial = partial(model)
        jvp_args = (
            lambda x_t, t, r: model_partial(x_t, t, r),
            (x_t, t, r),
            (instantaneous_velocity, torch.ones_like(t), torch.zeros_like(r))
        )

        # pred_average_velocity, dudt = self.jvp_fn(*jvp_args, create_graph= self.create_graph)

        if self.create_graph:
            pred_average_velocity, dudt = self.jvp_fn(*jvp_args, create_graph=True)
        else:
            pred_average_velocity, dudt = self.jvp_fn(*jvp_args)

        target_average_velocity = instantaneous_velocity + (r - t) * dudt


        loss = F.mse_loss(pred_average_velocity, self.stopgrad(target_average_velocity))

        return {
            "loss": loss,
            "x_0": x_0,
            "x_1": x_1,
            "t": t,
            "r": r,
            "x_t": x_t,
            "u_t": target_average_velocity,
            "pred": pred_average_velocity,
            "v_t": instantaneous_velocity,
        }

        




