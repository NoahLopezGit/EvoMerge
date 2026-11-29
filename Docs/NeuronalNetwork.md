# Neuronal network

`NeuronalNetwork` is a stateful recurrent neural network intended for evolutionary training. Its constructor accepts inherited weights and per-neuron malleability. During an episode, the model can adapt its effective weights using a local Hebbian rule. The rule uses neural activity alone, with no reward signal or backpropagation. Evolutionary selection, mutation, crossover, and genome serialization are outside the model.

## Genome and connectivity

For a network of $N$ neurons, `weights` is an $N \times N$ matrix. Entry `weights[target, source]` is the weight from the source neuron to the target neuron. The first `input_count` neurons are clamped to observations, the last `output_count` neurons are read as outputs, and any neurons in between are hidden. The input and output groups must both be nonempty and disjoint. Hidden and output neurons can receive connections from any neuron, including themselves. Output neurons can also feed signals back into the network.

At construction, the model marks a connection as present if its inherited weight is nonzero, its absolute value is at least `prune_threshold`, and its target is a hidden or output neuron. Negative weights can therefore survive pruning, and weights exactly at the threshold are kept if nonzero. The model builds a baseline by setting all absent entries to zero. This mask stays fixed for the lifetime of the instance, even if an existing connection's effective weight crosses zero during learning. The model uses dense NumPy arrays, so pruning does not reduce the size of the matrix multiplication.
TODO, look into adding spontaneous connections/weight udpates to prevent new growth from being stalled.
TODO, look into baseline adjust over time (if neuron is repeatedly activating then baseline should shift to learn).

| Constructor argument | Meaning |
| --- | --- |
| `weights` | Square matrix of finite inherited weights, each within the configured weight limit. |
| `malleability` | One value in `[0, 1]` per neuron. Each value scales changes to that neuron's incoming weights. Values for clamped inputs are unused. |
| `input_count`, `output_count` | Positive integer group sizes whose sum is at most $N$. |
| `activation_decay=0.5` | Fraction of each hidden or output neuron's previous activation replaced by its new response. Range `[0, 1]`. |
| `plasticity_decay=0.01` | Strength of the pull toward baseline weights. Range `[0, 1]`. |
| `prune_threshold=0.0` | Minimum inherited weight magnitude for a present connection. Range `[0, weight_limit]`. |
| `weight_limit=1.0` | Positive finite bound on the magnitude of inherited and effective weights. |
| `seed=None` | Optional seed for random activation initialization. |

## One network tick

`step(observation, learn=True)` takes a finite one-dimensional vector of length `input_count` and returns a copy of the updated output activations.

1. Build a source vector $s$ using the current observation for the input neurons and the previous activations for the hidden and output neurons.
2. Compute the response of every hidden and output neuron from that same source vector and the current effective weights $W$. Store the observation as the input activations and update the other activations together. For target neuron $i$ and activation decay $d$,

   $$
   a_i^{\mathrm{new}} = (1-d)a_i^{\mathrm{old}} + d\,\tanh\!\left(\sum_j W_{ij}s_j\right).
   $$

   A decay of zero keeps the previous hidden and output activations. A decay of one replaces them with the new responses. A self-connection uses the target neuron's previous activation through the weighted sum, in addition to the direct carryover in the first term.
3. If `learn=True`, update the effective weights as described below. These weights are used on the next tick.

## Hebbian plasticity

For each present connection from source $j$ to target $i$, let $m_i$ be the target neuron's malleability, $B_{ij}$ the baseline weight, $p$ the plasticity decay, and $L$ the weight limit. The update is

$$
W_{ij}^{\mathrm{new}} =
\operatorname{clip}\!\left(
 W_{ij} + m_i\left[a_i^{\mathrm{new}}\,\operatorname{clip}(s_j,-1,1)
 - p(W_{ij}-B_{ij})\right],
 -L,L
\right).
$$

The activity product uses the source value from the current tick and the target's newly blended activation. Matching signs increase the weight through the Hebbian term, and opposite signs decrease it. Source clipping applies during learning only. The decay term pulls the weight toward its baseline, and zero malleability freezes the target's incoming weights. Absent connections stay zero. Passing `learn=False` advances activations while skipping the entire weight update.

## Episode state

Construction calls `reset()`. Each reset restores effective weights to the pruned baseline, initializes input activations to zero, and samples hidden and output activations uniformly from `[-1, 1)`. Passing `reset(seed=...)` restarts the random number generator with that seed. A reset without a seed continues the generator's current sequence.

`inherited_weights` returns a copy of the original constructor weights, including pruned entries. `weights` and `activations` return copies of the current effective weights and activations.
