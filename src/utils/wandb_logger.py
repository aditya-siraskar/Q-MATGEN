"""
Weights & Biases logging utilities.
"""

import wandb
from pathlib import Path
from typing import Any, Dict, Optional


def init_wandb(
    project: str = "q-matgen",
    run_name: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    tags: Optional[list] = None,
) -> wandb.run:
    return wandb.init(
        project=project,
        name=run_name,
        config=config or {},
        tags=tags or [],
    )


def log_model_checkpoint(path: str, artifact_name: str = "model") -> None:
    artifact = wandb.Artifact(artifact_name, type="model")
    artifact.add_file(path)
    wandb.log_artifact(artifact)


def log_structure_image(image_path: str, caption: str = "") -> None:
    wandb.log({"structure": wandb.Image(image_path, caption=caption)})
