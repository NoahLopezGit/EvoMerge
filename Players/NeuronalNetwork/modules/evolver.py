"""Binary genome encoding and fixed-size genetic operators."""

import struct

import numpy as np

from .neuronal_network import NeuronalNetwork


class Evolver:
    """Encode networks and create new genomes with a seedable generator."""

    _MAGIC = b"EVN1"
    _HEADER = struct.Struct("<4sIIIdddd")

    def __init__(self, *, seed=None):
        self._rng = np.random.default_rng(seed)

    @classmethod
    def encode(cls, network):
        """Encode the inherited parameters of a NeuronalNetwork as bytes."""
        genes = network.genome_parameters
        weights = genes["weights"]
        header = cls._HEADER.pack(
            cls._MAGIC, weights.shape[0], genes["input_count"], genes["output_count"],
            genes["activation_decay"], genes["plasticity_decay"],
            genes["prune_threshold"], genes["weight_limit"],
        )
        return (header + weights.astype("<f8", copy=False).tobytes()
                + genes["malleability"].astype("<f8", copy=False).tobytes())

    @classmethod
    def decode(cls, genome, *, seed=None):
        """Build a fresh NeuronalNetwork from a binary genome."""
        if len(genome) < cls._HEADER.size:
            raise ValueError("genome header is incomplete")
        magic, count, inputs, outputs, decay, plasticity, threshold, limit = (
            cls._HEADER.unpack_from(genome)
        )
        if magic != cls._MAGIC:
            raise ValueError("unsupported genome format")
        weight_count = count * count
        if len(genome) != cls._HEADER.size + 8 * (weight_count + count):
            raise ValueError("genome payload size does not match neuron count")
        values = np.frombuffer(genome, dtype="<f8", offset=cls._HEADER.size)
        return NeuronalNetwork(
            values[:weight_count].reshape(count, count), values[weight_count:],
            inputs, outputs, activation_decay=decay, plasticity_decay=plasticity,
            prune_threshold=threshold, weight_limit=limit, seed=seed,
        )

    def mutate(self, genome, *, rate=0.05, scale=0.1):
        """Perturb each active target's weight and malleability genes independently."""
        if not 0 <= rate <= 1 or not np.isfinite(scale) or scale < 0:
            raise ValueError("rate must be in [0, 1] and scale must be finite and nonnegative")
        genes = self.decode(genome).genome_parameters
        targets = slice(genes["input_count"], None)
        limit = genes["weight_limit"]
        for name, lower, upper in (("weights", -limit, limit), ("malleability", 0, 1)):
            values = genes[name][targets]
            selected = self._rng.random(values.shape) < rate
            noise = self._rng.normal(0.0, scale, size=np.count_nonzero(selected))
            values[selected] = np.clip(values[selected] + noise, lower, upper)
        return self.encode(NeuronalNetwork(**genes))

    def crossover(self, first_genome, second_genome):
        """Choose each weight and malleability gene from either parent equally."""
        first = self.decode(first_genome).genome_parameters
        second = self.decode(second_genome).genome_parameters
        if (first["weights"].shape != second["weights"].shape
                or first["input_count"] != second["input_count"]
                or first["output_count"] != second["output_count"]):
            raise ValueError("parents must have the same neuron layout")
        if first["weight_limit"] != second["weight_limit"]:
            raise ValueError("parents must have the same weight_limit")
        for name in ("weights", "malleability"):
            choose_second = self._rng.random(first[name].shape) < 0.5
            first[name][choose_second] = second[name][choose_second]
        for name in ("activation_decay", "plasticity_decay", "prune_threshold"):
            if self._rng.random() < 0.5:
                first[name] = second[name]
        return self.encode(NeuronalNetwork(**first))
