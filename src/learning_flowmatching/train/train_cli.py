# src/learning_flowmatching/train/train_cli.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import torch
import tyro
from tqdm.auto import tqdm

from learning_flowmatching.utils import visualization
from learning_flowmatching.train.prepare_dataset import TOY_DATASETS, ToyDatasetName, SyntheticDataset
from learning_flowmatching.inference.solver import TimeBroadcastWrapper
from learning_flowmatching.utils.utils import set_seed

from learning_flowmatching.method import VanillaCFM, MeanFlow, ImprovedMeanFlow, AlphaFlow
from learning_flowmatching.models import MlpModel, MeanFlowMlpModel


METHODS = {
    "vanilla_cfm": VanillaCFM,
    "meanflow": MeanFlow,
    "improved_meanflow": ImprovedMeanFlow,
    "alphaflow": AlphaFlow,
}

MODELS = {
    "mlp": MlpModel,
    "meanflow_mlp": MeanFlowMlpModel,
}

@dataclass
class ScriptArguments:
    dataset: ToyDatasetName = "checkerboard"
    output_dir: Path = Path("../../../outputs")

    method: Literal["vanilla_cfm", "meanflow", "improved_meanflow", "alphaflow"] = "alphaflow"
    model: Literal["mlp", "meanflow_mlp"] = "meanflow_mlp"

    learning_rate: float = 1e-3
    batch_size: int = 4096
    iterations: int = 20000
    log_every: int = 2000
    hidden_dim: int = 512
    seed: int = 74
    sigma_min: float = 0.0
    flow_ratio: float = 0.25 # 0.75
    visualize: bool = True
    intermediate_infer: bool = True

    start_k_ratio: float = 0.375
    end_k_ratio: float = 0.625
    gamma: float = 10.0
    eta: float = 1e-3

    plot_num_samples: int = 1_000_000
    plot_step_size: float = 0.05 
    plot_sample_steps: int = 10
    plot_ode_method: str = "midpoint"
    plot_nfe_list = (1, 2, 4, 8, 16, 32, 64)

def build_model(args: ScriptArguments, dataset: SyntheticDataset) -> torch.nn.Module:
    if args.model == "mlp":
        return MlpModel(
            dim=dataset.dim,
            time_dim=1,
            hidden_dim=args.hidden_dim,
        )

    if args.model == "meanflow_mlp":
        return MeanFlowMlpModel(
            dim=dataset.dim,
            time_dim=2,
            hidden_dim=args.hidden_dim,
        )


    raise ValueError(f"Unknown model: {args.model}")


def build_method(args: ScriptArguments) -> torch.nn.Module:
    if args.method == "vanilla_cfm":
        return VanillaCFM(sigma_min=args.sigma_min)

    if args.method == "meanflow":
        return MeanFlow()

    if args.method == "improved_meanflow":
        return ImprovedMeanFlow()

    if args.method == "alphaflow":
        return AlphaFlow(total_k=args.iterations, start_k_ratio= args.start_k_ratio, end_k_ratio= args.end_k_ratio)

    raise ValueError(f"Unknown method: {args.method}")

def main(args: ScriptArguments) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    output_dir = args.output_dir / args.method / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using device:   {device}")
    print(f"Dataset:        {args.dataset}")
    print(f"Method:         {args.method}")
    print(f"Model:          {args.model}")

    dataset: SyntheticDataset = TOY_DATASETS[args.dataset](device=device)

    model = build_model(args, dataset).to(device)
    method = build_method(args).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    losses: list[float] = []

    model.train()
    for global_step in tqdm(range(args.iterations), desc="Training", dynamic_ncols=True):
        x_1 = dataset.sample(args.batch_size)

        optimizer.zero_grad()
        out = method(model=model, x_1= x_1, k=global_step)
        loss = out["loss"]

        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if (global_step + 1) % args.log_every == 0:
            tqdm.write(
                f"| step: {global_step + 1:6d} "
                f"| loss: {loss.item():8.4f} |"
            )

    model.eval()
    torch.save(model.state_dict(), output_dir / "ckpt.pth")

    if args.visualize: 

        
        if args.sigma_min == 0.0:
            shared_x_init = torch.randn(args.plot_num_samples, 2, device=device)
        else:
            shared_x_init = args.sigma_min * torch.randn(args.plot_num_samples, 2, device=device)

        visualization.plot_loss_curve(
            losses=losses,
            output_path=output_dir / "losses.png",
        )

        wrapped_model = TimeBroadcastWrapper(model)

        visualization.plot_sampling_evolution(
            method=args.method,
            model=wrapped_model,
            x_init=shared_x_init,
            dataset=dataset,
            output_dir=output_dir,
            filename=f"ode_sampling_evolution_{args.dataset}.png",
        )

        visualization.save_vector_field_and_samples_as_gif(
            method=args.method,
            model=wrapped_model,
            x_init=shared_x_init,
            dataset=dataset,
            output_dir=output_dir,
            filename=f"vector_field_and_samples_{args.dataset}.gif",
        )

        # visualization.plot_likelihood(
        #     flow=wrapped_model,
        #     dataset=dataset,
        #     output_dir=output_dir,
        #     filename=f"likelihood_{args.dataset}.png",
        # )

        visualization.plot_nfe_comparison(
            method=args.method,
            model=wrapped_model,
            dataset=dataset,
            nfe_list=(1, 2, 4, 8, 16, 32, 64),
            num_samples=args.plot_num_samples,
            x_init=shared_x_init,
            output_dir=output_dir,
            filename=f"nfe_comparison_{args.dataset}.png",
        )


if __name__ == "__main__":
    main(tyro.cli(ScriptArguments))