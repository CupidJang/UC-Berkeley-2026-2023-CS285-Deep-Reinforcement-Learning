"""Train and evaluate a Push-T imitation policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import tyro
import wandb
from torch.utils.data import DataLoader
from tqdm import tqdm  

from hw1_imitation.data import (
    Normalizer,
    PushtChunkDataset,
    download_pusht,
    load_pusht_zarr,
)
from hw1_imitation.model import build_policy, PolicyType
from hw1_imitation.evaluation import Logger , evaluate_policy

LOGDIR_PREFIX = "exp"


@dataclass
class TrainConfig:
    # The path to download the Push-T dataset to.
    data_dir: Path = Path("data")

    # The policy type -- either MSE or flow.
    policy_type: PolicyType = "mse"
    # The number of denoising steps to use for the flow policy (has no effect for the MSE policy).
    flow_num_steps: int = 10
    # The action chunk size.
    chunk_size: int = 8

    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 0.0
    hidden_dims: tuple[int, ...] = (256, 256, 256)
    # The number of epochs to train for.
    num_epochs: int = 400
    # How often to run evaluation, measured in training steps.
    eval_interval: int = 10_000
    num_video_episodes: int = 5
    video_size: tuple[int, int] = (256, 256)
    # How often to log training metrics, measured in training steps.
    log_interval: int = 100
    # Random seed.
    seed: int = 42
    # WandB project name.
    wandb_project: str = "hw1-imitation"
    # Experiment name suffix for logging and WandB.
    exp_name: str | None = None


def parse_train_config(
    args: list[str] | None = None,
    *,
    defaults: TrainConfig | None = None,
    description: str = "Train a Push-T MLP policy.",
) -> TrainConfig:
    defaults = defaults or TrainConfig()
    return tyro.cli(
        TrainConfig,
        args=args,
        default=defaults,
        description=description,
    )


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def config_to_dict(config: TrainConfig) -> dict[str, Any]:
    data = asdict(config)
    for key, value in data.items():
        if isinstance(value, Path):
            data[key] = str(value)
    return data


def run_training(config: TrainConfig) -> None:
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    zarr_path = download_pusht(config.data_dir)
    states, actions, episode_ends = load_pusht_zarr(zarr_path)
    normalizer = Normalizer.from_data(states, actions)

    dataset = PushtChunkDataset(
        states,
        actions,
        episode_ends,
        chunk_size=config.chunk_size,
        normalizer=normalizer,
    )

    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
    )

    model = build_policy(
        config.policy_type,
        state_dim=states.shape[1],
        action_dim=actions.shape[1],
        chunk_size=config.chunk_size,
        hidden_dims=config.hidden_dims,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters() , lr=config.lr , weight_decay=config.weight_decay)

    exp_name = f"seed_{config.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if config.exp_name is not None:
        exp_name += f"_{config.exp_name}"
    log_dir = Path(LOGDIR_PREFIX) / exp_name
    wandb.init(
        project=config.wandb_project, config=config_to_dict(config), name=exp_name
    )
    logger = Logger(log_dir)

    ### TODO: PUT YOUR MAIN TRAINING LOOP HERE ###
    step_count = 0
    total_loss = 0
    pbar = tqdm(total=config.num_epochs * len(loader), desc="train", dynamic_ncols=True)  
    for epoch in range(config.num_epochs):
        for x_batch , y_batch in loader:
            x_batch , y_batch = x_batch.to(device) , y_batch.to(device)
            loss = model.compute_loss(x_batch , y_batch)
            total_loss += loss.item()

            optimizer.zero_grad()   
            loss.backward()         
            optimizer.step()

            step_count += 1
            pbar.update(1)  

            if step_count % config.log_interval == 0:
                logger.log({"train/loss" : total_loss / config.log_interval} , step = step_count)
                pbar.set_postfix(loss=f"{total_loss / config.log_interval:.3f}")  
                total_loss = 0
            if step_count % config.eval_interval == 0:
                pbar.set_description("eval (100 episodes)")  
                evaluate_policy(model , normalizer , device , config.chunk_size , config.video_size ,
                                    config.num_video_episodes , config.flow_num_steps , step_count , logger)
                pbar.set_description("train")  
                model.train()

    # last eval if did not execute 154 line 
    if step_count % config.eval_interval != 0:
        pbar.set_description("final eval (100 episodes)")  
        evaluate_policy(model , normalizer , device , config.chunk_size , config.video_size ,
                        config.num_video_episodes , config.flow_num_steps , step_count , logger)
    pbar.close()  
    logger.dump_for_grading()      

def main() -> None:
    config = parse_train_config()
    run_training(config)

if __name__ == "__main__":
    main()
