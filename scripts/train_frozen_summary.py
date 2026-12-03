"""Retrain an arm's inference networks on top of its frozen summary networks.

The decisive test of whether an arm's summary network or its inference network fails on a test
case (`src/frozen_summary.py` explains the reasoning). Run it under a *reference* model, the
arm whose training data cover every test case of the study, and name the arm to test with
`frozen_summary_from`:

    python scripts/train_frozen_summary.py experiment=experiment_2 model=rdm_simple_meta \\
        frozen_summary_from=rdm_simple_upper

Each member of the arm's ensemble keeps its summary network, frozen, and gets a new inference
network trained on the reference model's simulator, at the reference's training budget and
`seed`. That is the same stream the reference's own networks trained on, so the only thing
separating the result from the reference is the summary network. The result is checkpointed into
this run's directory, `<reference run>/frozen_summary_from=<arm>/`, where `predict_npe` and
`check_robustness` find it when given the same override:

    python scripts/predict_npe.py      experiment=experiment_2 model=rdm_simple_meta \\
        frozen_summary_from=rdm_simple_upper
    python scripts/check_robustness.py experiment=experiment_2 model=rdm_simple_meta \\
        frozen_summary_from=rdm_simple_upper

They score it against the reference's test data and MCMC fits, which use the reference's prior,
the prior the new inference networks were trained under. Read its `robustness/mmd.csv`
against two others, per case:

* **the reference's own**: what an inference network achieves with a summary network that
  was trained on the test region. If the frozen arm reaches it, the arm's embedding kept the
  information about `theta` there, and the arm's own error came from its inference network;
* **the arm's own**: if the frozen arm stays near that, retraining the inference network did
  not help, and the summary network is where the information was lost.

Run the reference itself as an arm too, `frozen_summary_from=<reference>`. It retrains the
reference's own inference networks on their own summary networks, so it should come out at the
reference's mismatch; a gap there would be the cost of retraining the inference network alone,
and has to be subtracted before any other arm is read.

`slurm/frozen_summary_all.sh` submits all three stages for the RDM arms of studies 2 and 5.
"""

import logging

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from frozen_summary import frozen_summary_checkpoint, load_frozen_summary_ensemble
from training import train_and_score

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def train_frozen_summary(cfg: DictConfig):
    """Freeze `frozen_summary_from`'s summary networks and train new inference networks under this model.

    No keras import here: `frozen_summary` and `training` import it behind bayesflow, which is
    what selects the JAX backend.
    """
    logger.info(
        "Freezing the summary networks of %s, read from %s",
        cfg["frozen_summary_from"],
        frozen_summary_checkpoint(cfg),
    )

    approximator = load_frozen_summary_ensemble(cfg)
    simulator = instantiate(cfg["simulator"], _convert_="partial")

    train_and_score(cfg, simulator, approximator, stage="train_frozen_summary")


if __name__ == "__main__":
    train_frozen_summary()
