import torch
import torch.nn.functional as F 
from torch import nn, Tensor
from functools import partial

class AlphaFlow(nn.Module):
    """
    MeanFlow-style objective.

    Convention:
        x_0 : noise
        x_1 : data
        alpha: 1 -> 0
    """
    def __init__(
        self, 
        sigma_min: float = 0.0, 
        flow_ratio: float = 0.75, 
        time_dist: tuple = ("uniform",), 
        jvp_api: str = "funtorch",
        total_k: int = 20000,
        start_k_ratio: float = 0.375,
        end_k_ratio: float = 0.625,
        gamma: float = 10.0,
        eta: float = 1e-3,
        ):
        super().__init__()
        self.sigma_min = sigma_min
        self.flow_ratio = flow_ratio
        self.time_dist = time_dist
        self.jvp_api = jvp_api

        self.k_s = total_k * start_k_ratio
        self.k_e = total_k * end_k_ratio
        self.gamma = gamma
        self.eta = eta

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

    def sample_alpha(self, k): # k is training iterations
        # k_s : start schedule iterations
        # k_e : end schedule iterations
        # k : current iteration,
        # eta : clamlping value
        if k <= self.k_s:
            return 0.0
        if k >= self.k_e:
            return 1.0

        scale = 1 / (self.k_e - self.k_s)
        offset = - (self.k_s + self.k_e) / 2 * scale
        x = (scale * k + offset) * self.gamma
        alpha = 1 - torch.sigmoid(torch.tensor(x))
        alpha = alpha.item()  

        if alpha > (1 - self.eta):
            return 0.0
        elif alpha < self.eta:
            return 1.0
        else:
            return 1 - alpha

    def sample_path(self, x_1: Tensor, k: int):
        device = x_1.device
        batch_size = x_1.shape[0]

        x_0 = self.sample_noise_like(x_1)
        t, r = self.sample_t_r(batch_size, device) # [B, 1]
        alpha = self.sample_alpha(k)
        s = (1 - alpha) * r + alpha * t # since alpha here start from 0 to 1, s begins with t to r
        # if alpha is 0 -> s : r
        # if alpha is 1 -> s : t

        t_b = t
        r_b = r
        s_b = s
        while t_b.ndim < x_1.ndim:
            t_b = t_b.unsqueeze(-1)
            r_b = r_b.unsqueeze(-1)
            s_b = s_b.unsqueeze(-1)

        x_t = (1.0 - t_b) * x_0 + t_b * x_1
        target_instantaneous_velocity = x_1 - x_0

        return x_0, x_1, t, r, alpha, s, x_t, target_instantaneous_velocity

    def forward(self, model:nn.Module, x_1: Tensor, k: int, **model_extras):
        x_0, x_1, t, r, alpha, s, x_t, target_instantaneous_velocity = self.sample_path(x_1, k)

        model_partial = partial(model)
        jvp_args = (
            lambda x_t, t, r: model_partial(x_t, t, r),
            (x_t, t, r),                             
            (target_instantaneous_velocity, torch.ones_like(t), torch.zeros_like(r))
        )


        # alpha starting from 1 to 0
        # when alpha is 1, where s is t
        # print(f"alpha: {alpha}")
        if alpha == 1: # mean flow
            # print(f"here begins meanflow")
            if self.create_graph:
                pred_average_velocity, dudt = self.jvp_fn(*jvp_args, create_graph=True)
            else:
                pred_average_velocity, dudt = self.jvp_fn(*jvp_args)
            target_average_velocity = target_instantaneous_velocity - (t - r) * dudt

            error = self.stopgrad(target_average_velocity) - pred_average_velocity
        else :  # compound of starting from vanilla flow matching to mean flow
            # print("starting from vanilla flow matching")
            pred_average_velocity = model(x_t, t, r)
            x_s = x_t + (s - t) * target_instantaneous_velocity # so here starting from alpha ==1 
            target_average_velocity =  (1 - alpha) * target_instantaneous_velocity + (alpha) * model(x_s, s, r)
            error = (self.stopgrad(target_average_velocity )- pred_average_velocity) / max(1 - alpha, self.eta)

            # Note that, model(x_s, s, r) should be bigger whenerver the training goes on.
            # Which means, alpha should be bigger
            # in our case, we started alpha from 0 to 1

        if k % 2000 == 0 :
            print("alpha =", alpha)
            print("||pred|| =", pred_average_velocity.norm(dim=1).mean().item())
            print("||target|| =", target_average_velocity.norm(dim=1).mean().item())
            if alpha != 1:
                print("||(alpha) * model(x_s, s, r)|| ", (alpha) * model(x_s, s, r).norm(dim=1).mean().item()) 
            print("||target - v|| =", (target_average_velocity - target_instantaneous_velocity).norm(dim=1).mean().item())

        loss = (error ** 2).mean()
        #loss = F.mse_loss(pred_average_velocity, self.stopgrad(target_average_velocity))
        # error = pred_average_velocity - self.stopgrad(target_average_velocity)
        # loss = (error.pow(2).mean()) / max(1 - alpha, self.eta)
        return {
            "loss": loss,
            "x_0": x_0,
            "x_1": x_1,
            "alpha": alpha,
            "t": t,
            "r": r,
            "s": s,
            "x_t": x_t,
            "target_average_velocity": target_average_velocity,
            "pred": pred_average_velocity,
        }

        




