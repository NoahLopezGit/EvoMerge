# Evolver

`Evolver` encodes inherited `NeuronalNetwork` parameters and creates new genomes through mutation and crossover. Genomes are immutable bytes with a versioned header followed by dense weights and per-neuron malleability values stored as little-endian float64 values.

- `encode(network)` stores the original weights, malleability, neuron layout, and network hyperparameters. Learned weights and activations are episode state.
- `decode(genome, seed=None)` returns a fresh network with the inherited parameters and freshly initialized activations. Pass a seed to reproduce the starting activations.
- `mutate(genome, rate=0.05, scale=0.1)` independently selects weight and malleability genes for hidden and output targets with probability `rate`. It adds Gaussian noise with standard deviation `scale` and clips each result to its allowed range. Selected weight genes can include zeros or pruned entries, so mutation can change which connections are present in the decoded network. Layout and global hyperparameters are copied as supplied.
- `crossover(first_genome, second_genome)` picks each weight, malleability value, and each of the two decay settings and pruning threshold independently from either parent with equal probability. Parents must have the same neuron layout and weight limit.

```python
from Players.NeuronalNetwork.evolver import Evolver

evolver = Evolver(seed=42)
first_genome = evolver.encode(first_network)
second_genome = evolver.encode(second_network)
child_genome = evolver.mutate(evolver.crossover(first_genome, second_genome))
child_network = evolver.decode(child_genome, seed=7)
```
