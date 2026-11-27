"""Fit an approximator and score it, for every script that trains one.

`scripts/train_npe.py` trains the networks the studies read; `scripts/train_frozen_summary.py`
retrains only the inference networks, on top of a trained arm's frozen summary networks. The
second is read against the first, so the two have to train alike: same optimizer and schedule,
same budget, same simulated stream for the same `seed`, same diagnostics. Both therefore go
through `train_and_score`, which is `train_npe`'s body as it was, moved here unchanged.
"""

import logging

# Ahead of keras, and not only alphabetically: importing bayesflow is what sets KERAS_BACKEND
# to jax, and keras picks its backend once, at its own import. The scripts import keras only
# through this module and `frozen_summary` for that reason.
import bayesflow as bf
import jax
import keras
import matplotlib.pyplot as plt
import numpy as np
from hydra.utils import instantiate

from artifacts import Artifacts
from config import get_param_names
from ensemble import num_members
from metrics import diagnostic_summary
from timing import TimingLog
from timing import run_labels

logger = logging.getLogger(__name__)


def train_and_score(cfg, simulator, approximator, stage="train_npe"):
    """Compile and fit `approximator` on `simulator`, then score it per trial count in `diag_num_obs`.

    Returns one `diagnostic_summary` per trial count. `stage` names the timing table, written
    to `timing/<stage>.csv` in the run directory.
    """
    optimizer = instantiate(cfg["optimizer"], _convert_="partial")

    approximator.compile(optimizer)

    # The one-off cost the rest of the pipeline amortizes: recorded here, in the run directory,
    # so it is measured on the same hardware and the same configuration as the network it
    # produced. `num_datasets` is what those seconds bought -- the simulated datasets the fit
    # consumed -- and `num_members` how many networks were trained out of them at once, since
    # an ensemble trains its members in one Keras model at `ensemble_size` times the cost per
    # step. `num_obs` stays blank: the design simulator randomizes the trial count per dataset.
    timings = TimingLog(Artifacts(cfg).csv("timing", stage), run_labels())

    with timings.timed(
        "train",
        num_datasets=cfg["epochs"] * cfg["iterations_per_epoch"] * cfg["batch_size"],
        num_members=num_members(approximator),
        epochs=cfg["epochs"],
    ):
        history = approximator.fit(
            epochs=cfg["epochs"],
            num_batches=cfg["iterations_per_epoch"],
            batch_size=cfg["batch_size"],
            callbacks=instantiate(cfg["callbacks"], _convert_="partial"),
            simulator=simulator,
            # Keras defaults to cpu_count() loader threads, which all share this simulator's
            # SplittableKeys -- so the training stream depended on thread
            # interleaving and `seed` did not fully determine a run. Now that a batch takes ~4 ms
            # to simulate rather than ~470, single-threaded loading costs nothing and buys
            # reproducibility.
            workers=1,
        )

    _ = bf.diagnostics.plots.loss(history)
    plt.savefig("loss_history.png")

    # Scored at every trial count in `diag_num_obs` and averaged, rather than at one. The
    # architecture the sweep selects here has to serve all six studies, and they read the
    # networks at 500 (studies 2, 3, 5 and 6), at the empirical subjects' 93-100 (study 4) and
    # across 50-1200 (study 1); a single num_obs -- it was 1000, the top of the training grid --
    # scored it at the one count none of them use, while set size is exactly what the summary
    # network's pooling generalizes over.
    scores = []

    for num_obs in cfg["diag_num_obs"]:
        diag_sample = simulator.sample(cfg["diag_batch_size"], num_obs=np.array(num_obs))

        # Timed alongside the fit because it is the same posterior sampling `predict_npe` does,
        # at four trial counts and a known batch size -- the amortized per-dataset cost, read
        # off the network that was just trained. The first of these calls also pays for the
        # sampling function's XLA compilation.
        with timings.timed(
            "diagnostics",
            num_datasets=cfg["diag_batch_size"],
            num_obs=num_obs,
            num_draws=cfg["diag_num_posterior_samples"],
            num_members=num_members(approximator),
        ):
            posterior_samples = approximator.sample(
                num_samples=cfg["diag_num_posterior_samples"],
                conditions=diag_sample,
                # Sequentially, `diag_sample_batch_size` datasets at a time, because the whole
                # batch at once does not fit: the summary network's attention over a dataset's
                # trials is quadratic in `num_obs`, so at the sweep's batch of 1000 and the top
                # of `diag_num_obs` it asks for ~15 GiB in one allocation. Chunking slices
                # the conditions and nothing else -- the summary network and the integrator
                # both see whole datasets -- so this costs wall-clock, not diagnostics.
                batch_size=cfg["diag_sample_batch_size"],
            )

        summary = diagnostic_summary(posterior_samples, diag_sample, get_param_names(cfg))
        logger.info("Diagnostics at num_obs=%s: %s", num_obs, summary)
        scores.append(summary)

    return scores


def release_compiled_programs():
    """Hand a trained model's compiled programs back, before the next trial in the process starts.

    The sweep runs every trial in one process, and each trial compiles its own train step and
    sampler, whose kernels and CUDA graphs live in the driver's memory, outside XLA's
    preallocated pool. JAX's jit caches and the Keras model keep them alive, so they accumulate
    trial after trial in the ~10% of the slice slurm/sweep.sh leaves the driver -- until a late,
    small trial dies instantiating a graph (`CUDA_ERROR_OUT_OF_MEMORY` in `jit_greater`, trial
    20 of 20) though every corner of the search space passes in a job of its own. Harmless
    outside the sweep. The caller drops its own reference to the model first.
    """
    keras.backend.clear_session()
    jax.clear_caches()
