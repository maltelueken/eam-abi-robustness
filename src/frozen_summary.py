"""A trained arm's summary networks, frozen, under freshly initialised inference networks.

This answers a question the summary-space distances cannot: when an arm's NPE drifts from MCMC
on a test case, was its summary network or its inference network the problem? A large distance
between test and training data in `g_psi(x)` only shows that the summary network *separates*
them, and a summary network that keeps what the data say about `theta` should separate data
from different regions of parameter space. The inference network is downstream of that same
distance and sees embeddings it never trained on, so the error could be either network's.

The test is an intervention. Keep an arm's summary network exactly as trained, give it a new
inference network, and train only that on a simulator whose training data cover the test cases.
`scripts/train_frozen_summary.py` does the training; `predict_npe` and `check_robustness` then
run unchanged on the result. If the new inference network brings the arm's embedding to the
reference network's mismatch, the embedding kept the information and the arm's own inference
network was the part that failed. If not, the summary network lost information there.

What is frozen is the whole function the summary network implements, which is more than the
network: `standardize: all` standardizes `summary_variables` *before* the summary network, and
the running statistics doing it live in the approximator's `Standardization` layer, not in the
summary network. `FrozenSummary` carries that layer with the network and calls it at the
inference stage, the only stage at which `Standardize` does not update its moments. The new
approximator is then told not to standardize `summary_variables` itself. What it does
standardize, the targets and `sqrt(num_obs)`, it standardizes by its own training data, as a
newly trained network should.

`tests/test_frozen_summary.py` guards both halves: the frozen embedding equals the trained
arm's, before and after training and across a save and load, and training moves the inference
network only.
"""

import bayesflow as bf
import keras
from bayesflow.utils import layer_kwargs
from bayesflow.utils.decorators import sanitize_input_shape
from bayesflow.utils.serialization import deserialize, serialize
from hydra.utils import instantiate

from utils import get_checkpoint_path

SUMMARY_VARIABLES = "summary_variables"


@keras.saving.register_keras_serializable(package="eam_abi_robustness")
class FrozenSummary(bf.networks.SummaryNetwork):
    """A trained summary network and the standardization in front of it, both frozen.

    `standardization` is the trained approximator's `Standardize` layer for
    `summary_variables`, or `None` if that approximator did not standardize them.

    Registered with Keras, so a checkpoint holding one loads only once this module has been
    imported; `utils.load_approximator` imports it for that reason.
    """

    def __init__(self, summary_network, standardization=None, **kwargs):
        super().__init__(**kwargs)
        self.summary_network = summary_network
        self.standardization = standardization

        # Set after both layers are assigned: the setter recurses into the sublayers that exist
        # when it runs, which is what takes their weights out of `trainable_variables`.
        self.trainable = False

    @sanitize_input_shape
    def build(self, input_shape):
        # Both layers arrive built when frozen from a trained arm, and building them again would
        # reinitialise the weights being frozen. They arrive unbuilt only when a checkpoint is
        # deserialized, and Keras loads the saved weights into them after this returns.
        if self.standardization is not None and not self.standardization.built:
            self.standardization.build(input_shape)

        if not self.summary_network.built:
            self.summary_network.build(input_shape)

    def call(self, x, training=False, **kwargs):
        """Embed `x` exactly as the trained arm would.

        The inference stage, whatever the stage of the caller: `Standardize` updates its
        running moments whenever it is called at the training stage. `training` is accepted and
        ignored for the same reason; the summary networks here have no dropout and no batch
        statistics, so this only rules out a future architecture changing under the freeze.
        """
        if self.standardization is not None:
            x = self.standardization(x, stage="inference")

        return self.summary_network(x, training=False, **kwargs)

    def get_config(self):
        base_config = layer_kwargs(super().get_config())
        config = {"summary_network": self.summary_network, "standardization": self.standardization}

        return base_config | serialize(config)

    @classmethod
    def from_config(cls, config, custom_objects=None):
        return cls(**deserialize(config, custom_objects=custom_objects))


def frozen_summary_checkpoint(cfg):
    """The checkpoint of the arm named by `frozen_summary_from`, which that arm's `train_npe` wrote.

    That run directory is `frozen_summary_path` (`conf/experiment/experiment_1.yaml`): the arm's
    own, under this run's experiment and inference method, without overrides. The filename comes
    from the ModelCheckpoint callback, as for every other checkpoint read.
    """
    if cfg.get("frozen_summary_from") is None:
        msg = (
            "frozen_summary_from is not set: name the trained arm whose summary networks to "
            "freeze, e.g. frozen_summary_from=rdm_simple_upper."
        )
        raise ValueError(msg)

    return get_checkpoint_path(cfg, run_dir=cfg["frozen_summary_path"])


def without_summary_variables(standardize):
    """The `standardize` setting minus `summary_variables`, which `FrozenSummary` now handles.

    `"all"` is spelled out, since `Standardization` reads it as every variable it is built with.
    """
    if standardize is None:
        return None

    if standardize == "all":
        return ["inference_variables", "inference_conditions"]

    if isinstance(standardize, str):
        standardize = [standardize]

    return [variable for variable in standardize if variable != SUMMARY_VARIABLES]


def summary_standardization(approximator):
    """`approximator`'s trained `Standardize` layer for `summary_variables`, or `None`."""
    layers = approximator.standardizer.standardize_layers

    if not layers or SUMMARY_VARIABLES not in layers:
        return None

    return layers[SUMMARY_VARIABLES]


def create_frozen_summary_ensemble(trained, inference_network, standardize):
    """An ensemble whose member `i` is `trained`'s member `i` with a new inference network.

    `trained` is the arm's loaded `EnsembleApproximator`. Each member keeps its adapter, its
    standardization of `summary_variables` and its summary network, all frozen, and gets a fresh
    inference network instantiated from the `inference_network` config node, so the new
    networks match the architecture the family was swept at. Members stay paired by name: the
    spread across the new members is still the spread of the arm's own summary networks.

    The adapter is the trained arm's, not this run's, since it decides what the frozen summary
    network is handed. One instance is shared by every member, as `create_ensemble_approximator`
    does, because `EnsembleApproximator` reads it off whichever member comes first.

    `standardize` is the setting the arm was trained with (`conf/approximator/*.yaml`); the new
    approximators standardize the same variables except `summary_variables`.
    """
    if not isinstance(trained, bf.approximators.EnsembleApproximator):
        msg = f"Expected the arm's trained EnsembleApproximator, got {type(trained).__name__}."
        raise TypeError(msg)

    adapter = trained.adapter

    approximators = {
        name: bf.approximators.ContinuousApproximator(
            adapter=adapter,
            inference_network=instantiate(inference_network, _convert_="partial"),
            summary_network=FrozenSummary(member.summary_network, summary_standardization(member)),
            standardize=without_summary_variables(standardize),
        )
        for name, member in trained.approximators.items()
    }

    return bf.approximators.EnsembleApproximator(approximators=approximators)


def load_frozen_summary_ensemble(cfg):
    """Load `frozen_summary_from`'s checkpoint and freeze it under new inference networks.

    The networks are configured by this run's `approximator` node, which for every arm of a
    family names the same inference network and the same `standardize` setting.
    `compile=False`: the arm's optimizer state belongs to the networks being replaced.
    """
    trained = keras.saving.load_model(frozen_summary_checkpoint(cfg), compile=False)

    return create_frozen_summary_ensemble(
        trained,
        inference_network=cfg["approximator"]["inference_network"],
        standardize=cfg["approximator"]["standardize"],
    )
