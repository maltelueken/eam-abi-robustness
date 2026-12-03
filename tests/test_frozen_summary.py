"""Guards for what makes scripts/train_frozen_summary.py an intervention on one network.

The result is read as "same summary network, new inference network", so two things must hold,
and neither shows up as a failure if it does not: a summary network that drifted during
retraining, or lost its input standardization, still trains, samples and scores.

* the frozen embedding is the trained arm's, standardization included, before training, after
  it, and across the checkpoint `predict_npe` reloads;
* training moves the inference networks and nothing upstream of them.

Small networks and a two-batch fit: neither property depends on the width or the budget.
"""

import os

import keras
import numpy as np
import pytest
from hydra import compose, initialize
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate

from frozen_summary import (
    FrozenSummary,
    create_frozen_summary_ensemble,
    frozen_summary_checkpoint,
    without_summary_variables,
)

CONFIG_PATH = "../conf"

ENSEMBLE_SIZE = 2
BATCH_SIZE = 4

SMALL = [
    f"approximator.ensemble_size={ENSEMBLE_SIZE}",
    "inference_mlp_depth=1",
    "inference_mlp_width=3",
    "summary_embed_depth=1",
    "summary_dim=4",
]


def build(overrides):
    """Compose the config with the Hydra runtime available (see `tests/test_config.py`)."""
    with initialize(version_base=None, config_path=CONFIG_PATH):
        cfg = compose(config_name="config", overrides=overrides, return_hydra_config=True)
        HydraConfig.instance().set_config(cfg)
        return cfg


def values(variables):
    return [np.array(variable) for variable in variables]


@pytest.fixture(scope="module")
def frozen_run(tmp_path_factory):
    """A trained arm, frozen from its reloaded checkpoint, then fitted for two batches.

    The arm is built rather than trained, with standardization moments set by hand: what has to
    survive is that the moments are the arm's, so they must not be the zero-count defaults, under
    which standardizing is the identity and losing it would go unseen.
    """
    cfg = build(["experiment=experiment_2", "model=rdm_simple_meta", *SMALL])
    simulator = instantiate(cfg["simulator"], _convert_="partial")

    arm = instantiate(cfg["approximator"], _convert_="partial")
    arm_batch = arm.build_dataset(simulator=simulator, adapter=arm.adapter, num_batches=1, batch_size=BATCH_SIZE)[0]
    arm.build_from_data(keras.tree.map_structure(keras.ops.convert_to_tensor, arm_batch))

    for index, member in enumerate(arm.approximators.values()):
        layer = member.standardizer.standardize_layers["summary_variables"]
        width = layer.moving_mean[0].shape[0]
        layer.moving_mean[0].assign(np.linspace(0.5, 1.0, width) + index)
        layer.moving_m2[0].assign(np.full(width, 40.0 * (index + 1)))
        layer.count[0].assign(10.0)

    path = tmp_path_factory.mktemp("arm") / "model.keras"
    arm.save(path)
    trained = keras.saving.load_model(path, compile=False)

    data = simulator.sample(BATCH_SIZE)
    arm_embeddings = {name: member.summarize(data) for name, member in trained.approximators.items()}

    frozen = create_frozen_summary_ensemble(
        trained,
        inference_network=cfg["approximator"]["inference_network"],
        standardize=cfg["approximator"]["standardize"],
    )

    batch = frozen.build_dataset(simulator=simulator, adapter=frozen.adapter, num_batches=1, batch_size=BATCH_SIZE)[0]
    frozen.build_from_data(keras.tree.map_structure(keras.ops.convert_to_tensor, batch))

    # After the build, which is what `fit` would do first: building has to leave the frozen
    # layers alone, since building them again would reinitialise them.
    frozen_embeddings = {name: member.summarize(data) for name, member in frozen.approximators.items()}

    members = frozen.approximators.values()
    summary_before = [values(member.summary_network.weights) for member in members]
    inference_before = [values(member.inference_network.trainable_weights) for member in members]

    frozen.compile(keras.optimizers.Adam(1e-2))
    frozen.fit(simulator=simulator, epochs=1, num_batches=2, batch_size=BATCH_SIZE, workers=1, verbose=0)

    return {
        "frozen": frozen,
        "data": data,
        "arm_embeddings": arm_embeddings,
        "frozen_embeddings": frozen_embeddings,
        "summary_before": summary_before,
        "inference_before": inference_before,
        "tmp": tmp_path_factory.mktemp("frozen"),
    }


def test_the_frozen_embedding_is_the_trained_arms(frozen_run):
    """The arm standardized `summary_variables` itself; the frozen network has to, in its place."""
    for name, embedding in frozen_run["arm_embeddings"].items():
        np.testing.assert_allclose(frozen_run["frozen_embeddings"][name], embedding, rtol=1e-6, atol=1e-6)


def test_the_new_approximators_leave_summary_variables_to_the_frozen_network(frozen_run):
    """Standardizing twice, once by the new approximator and once inside `FrozenSummary`, would
    hand the frozen network inputs on a scale it never saw."""
    for member in frozen_run["frozen"].approximators.values():
        assert isinstance(member.summary_network, FrozenSummary)
        assert "summary_variables" not in member.standardizer.standardize_layers
        assert set(member.standardizer.standardize_layers) == {"inference_variables", "inference_conditions"}


def test_training_moves_the_inference_networks_only(frozen_run):
    members = list(frozen_run["frozen"].approximators.values())

    for member, summary_before, inference_before in zip(
        members, frozen_run["summary_before"], frozen_run["inference_before"], strict=True
    ):
        frozen_ids = {id(variable) for variable in member.summary_network.weights}

        assert summary_before
        assert not frozen_ids & {id(variable) for variable in member.trainable_variables}

        for before, after in zip(summary_before, values(member.summary_network.weights), strict=True):
            np.testing.assert_array_equal(after, before)

        changed = [
            not np.array_equal(before, after)
            for before, after in zip(inference_before, values(member.inference_network.trainable_weights), strict=True)
        ]
        assert any(changed)

    for name, member in frozen_run["frozen"].approximators.items():
        np.testing.assert_allclose(
            member.summarize(frozen_run["data"]), frozen_run["arm_embeddings"][name], rtol=1e-6, atol=1e-6
        )


def test_the_checkpoint_reloads_with_the_frozen_embedding(frozen_run):
    """What `predict_npe` reads back, through `utils.load_approximator`'s import of the module."""
    path = frozen_run["tmp"] / "model.keras"
    frozen_run["frozen"].save(path)

    reloaded = keras.saving.load_model(path)

    for name, member in reloaded.approximators.items():
        assert isinstance(member.summary_network, FrozenSummary)
        np.testing.assert_allclose(
            member.summarize(frozen_run["data"]), frozen_run["arm_embeddings"][name], rtol=1e-6, atol=1e-6
        )


def test_the_arms_checkpoint_is_read_from_its_own_training_run():
    """The arm's `train_npe` run directory, in this run's experiment: not this run's own, which
    holds the reference model's networks, and not another study's."""
    cfg = build([
        "experiment=experiment_5",
        "model=rdm_simple_meta_acc_full",
        "frozen_summary_from=rdm_simple_meta_acc_high",
    ])
    path = frozen_summary_checkpoint(cfg)

    assert os.path.isabs(path), path
    assert path.endswith(
        os.path.join(
            "outputs", "experiment_5", "rdm_simple_meta_acc_high", "flow_matching", "checkpoints", "model.keras",
        ),
    )


def test_an_unnamed_arm_is_refused():
    with pytest.raises(ValueError, match="frozen_summary_from is not set"):
        frozen_summary_checkpoint(build(["experiment=experiment_2", "model=rdm_simple_meta"]))


@pytest.mark.parametrize(
    ("standardize", "expected"),
    [
        ("all", ["inference_variables", "inference_conditions"]),
        (["inference_variables", "summary_variables"], ["inference_variables"]),
        ("summary_variables", []),
        (None, None),
    ],
)
def test_summary_variables_are_dropped_from_the_standardize_setting(standardize, expected):
    assert without_summary_variables(standardize) == expected
