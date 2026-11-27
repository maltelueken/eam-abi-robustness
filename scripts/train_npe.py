"""Train a neural posterior estimator and report recovery diagnostics."""

import hydra
import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig

from training import release_compiled_programs, train_and_score


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def train_npe(cfg: DictConfig):
    """Fit the approximator, then score it on a freshly simulated diagnostic batch.

    The fit and the scoring are `training.train_and_score`, shared with
    `scripts/train_frozen_summary.py` so that the two train alike. Nothing here imports keras
    directly: `training` imports it behind bayesflow, which is what selects the JAX backend.
    """
    simulator = instantiate(cfg["simulator"], _convert_="partial")
    approximator = instantiate(cfg["approximator"], _convert_="partial")

    scores = train_and_score(cfg, simulator, approximator)

    # For the sweep, which runs every trial in this one process; see the function.
    del approximator
    release_compiled_programs()

    # Returned as a tuple of floats so the Optuna sweeper can optimize against these three
    # objectives; plain floats because the sweeper stores what it is handed.
    return tuple(float(value) for value in np.mean(scores, axis=0))


if __name__ == "__main__":
    train_npe()
