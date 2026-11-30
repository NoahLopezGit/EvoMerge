"""Create an initial binary genome for a NeuronalNetwork.

Run from the repository root.

Create a starter genome with 8 inputs and 4 outputs for LunarLander.

    python -m Players.NeuronalNetwork.bootstrap starter.bin --inputs 8 --outputs 4 --seed 42
"""

import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .modules.evolver import Evolver
    from .modules.neuronal_network import NeuronalNetwork
else:
    from modules.evolver import Evolver
    from modules.neuronal_network import NeuronalNetwork


def create_network(inputs, hidden, outputs, malleability, rng):
    """Create a network with random incoming weights for unclamped neurons."""
    count = inputs + hidden + outputs
    weights = np.zeros((count, count))
    # Scale the initial weights by fan-in to keep early responses from saturating.
    bound = 1 / np.sqrt(count)
    weights[inputs:] = rng.uniform(-bound, bound, (count - inputs, count))
    rates = np.zeros(count)
    rates[inputs:] = malleability
    return NeuronalNetwork(weights, rates, inputs, outputs, seed=int(rng.integers(2**32)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="New file to write the genome to")
    parser.add_argument("--inputs", type=int, default=104)
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--outputs", type=int, default=4)
    parser.add_argument("--malleability", type=float, default=0.01)
    parser.add_argument("--seed", type=int, help="Seed for reproducible initial weights")
    args = parser.parse_args()

    if args.inputs < 1 or args.outputs < 1 or args.hidden < 0:
        parser.error("inputs and outputs must be positive and hidden must be nonnegative")
    if not 0 <= args.malleability <= 1:
        parser.error("malleability must be in [0, 1]")
    if args.seed is not None and args.seed < 0:
        parser.error("seed must be nonnegative")

    rng = np.random.default_rng(args.seed)
    network = create_network(args.inputs, args.hidden, args.outputs, args.malleability, rng)

    try:
        with args.output.open("xb") as file:
            file.write(Evolver.encode(network))
    except OSError as error:
        parser.error(str(error))
    print(f"Wrote {args.output} ({args.inputs} inputs, {args.hidden} hidden, {args.outputs} outputs)")


if __name__ == "__main__":
    main()
