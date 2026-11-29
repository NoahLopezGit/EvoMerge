"""Stateful recurrent network with local Hebbian plasticity."""

import numpy as np


class NeuronalNetwork:
    """Dense genome with weights indexed by [target, source].

    The first input_count neurons are clamped to the observation each tick.
    The last output_count neurons are read as outputs and can feed back into
    the network. All unclamped neurons, including outputs, update together.

    activation_decay is the fraction of the previous activation replaced by
    the new tanh response each tick. plasticity_decay pulls effective weights
    toward their inherited values, scaled by each target's malleability.
    Zero and pruned connections stay absent throughout an episode.
    """

    def __init__(
        self,
        weights,
        malleability,
        input_count,
        output_count,
        *,
        activation_decay=0.5,
        plasticity_decay=0.01,
        prune_threshold=0.0,
        weight_limit=1.0,
        seed=None,
    ):
        initial_weights = np.array(weights, dtype=float, copy=True)
        if initial_weights.ndim != 2 or initial_weights.shape[0] != initial_weights.shape[1]:
            raise ValueError("weights must be a square matrix")
        neuron_count = initial_weights.shape[0]
        if any(
            isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer))
            or not 0 < count <= neuron_count
            for count in (input_count, output_count)
        ) or int(input_count) + int(output_count) > neuron_count:
            raise ValueError("input and output counts must define nonempty, disjoint groups")

        rates = np.array(malleability, dtype=float, copy=True)
        if rates.shape != (neuron_count,) or not np.all((0 <= rates) & (rates <= 1)):
            raise ValueError("malleability must contain one rate in [0, 1] per neuron")
        if not 0 <= activation_decay <= 1 or not 0 <= plasticity_decay <= 1:
            raise ValueError("decay values must be in [0, 1]")
        if not np.isfinite(weight_limit) or weight_limit <= 0:
            raise ValueError("weight_limit must be finite and positive")
        if not 0 <= prune_threshold <= weight_limit:
            raise ValueError("prune_threshold must be in [0, weight_limit]")
        if not np.all(np.abs(initial_weights) <= weight_limit):
            raise ValueError("weights must be finite and bounded by weight_limit")

        self._input_count = int(input_count)
        self._output_count = int(output_count)
        self._activation_decay = activation_decay
        self._plasticity_decay = plasticity_decay
        self._prune_threshold = prune_threshold
        self._weight_limit = weight_limit
        self._malleability = rates
        self._initial_weights = initial_weights
        self._connected = (initial_weights != 0) & (np.abs(initial_weights) >= prune_threshold)
        self._connected[:self._input_count] = False
        self._baseline = np.where(self._connected, initial_weights, 0.0)
        self._rng = np.random.default_rng(seed)
        self.reset()

    @property
    def genome_parameters(self):
        """Return inherited constructor arguments as independent values."""
        return dict(
            weights=self.inherited_weights,
            malleability=self._malleability.copy(),
            input_count=self._input_count,
            output_count=self._output_count,
            activation_decay=self._activation_decay,
            plasticity_decay=self._plasticity_decay,
            prune_threshold=self._prune_threshold,
            weight_limit=self._weight_limit,
        )

    @property
    def inherited_weights(self):
        """Return a copy of the original weights, including pruned entries."""
        return self._initial_weights.copy()

    @property
    def weights(self):
        """Return a copy of the current effective weights."""
        return self._weights.copy()

    @property
    def activations(self):
        return self._activations.copy()

    def reset(self, *, seed=None):
        """Restore inherited connectivity and randomize unclamped activations."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._weights = self._baseline.copy()
        self._activations = self._rng.uniform(-1.0, 1.0, self._weights.shape[0])
        self._activations[:self._input_count] = 0.0

    def step(self, observation, *, learn=True):
        """Advance one tick and return a copy of the output activations."""
        observation = np.asarray(observation, dtype=float)
        if observation.shape != (self._input_count,) or not np.all(np.isfinite(observation)):
            raise ValueError("observation must be a finite vector of length input_count")

        neurons = slice(self._input_count, None)
        source = self._activations.copy()
        source[:self._input_count] = observation
        response = np.tanh(self._weights[neurons] @ source)
        decay = self._activation_decay
        self._activations[:self._input_count] = observation
        self._activations[neurons] = (1.0 - decay) * source[neurons] + decay * response

        if learn:
            weights = self._weights[neurons]
            # Correlate the activity used on this tick with its resulting activity.
            correlation = np.outer(self._activations[neurons], np.clip(source, -1.0, 1.0))
            drift = weights - self._baseline[neurons]
            change = self._malleability[neurons, None] * (
                correlation - self._plasticity_decay * drift
            )
            np.clip(weights + self._connected[neurons] * change,
                    -self._weight_limit, self._weight_limit, out=weights)

        return self._activations[-self._output_count:].copy()
