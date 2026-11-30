"""Evolve a population of NeuronalNetworks on Gymnasium LunarLander-v3.

Run from the repository root.

Train for 100 generations and save the plot, scores, and winners under Data/lunar_lander_run_02.

    python -m Players.NeuronalNetwork.train_lunar_lander --generations 100 --top-percent 50 --episodes 3 --seed 42 --report-dir lunar_lander_run_02
"""

import argparse
import csv
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np

from .bootstrap import create_network
from .modules.evolver import Evolver


DATA_DIR = Path(__file__).resolve().parents[2] / "Data"


def score_genome(env, genome, episode_seeds):
    network = Evolver.decode(genome, seed=episode_seeds[0])
    total_reward = 0.0
    for seed in episode_seeds:
        observation, _ = env.reset(seed=seed)
        network.reset(seed=seed)
        while True:
            action = int(network.step(observation).argmax())
            observation, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
    return total_reward / len(episode_seeds)


def score_player(task):
    """Score one genome in a process with its own environment."""
    import gymnasium as gym

    genome, episode_seeds = task
    env = gym.make("LunarLander-v3")
    try:
        return score_genome(env, genome, episode_seeds)
    finally:
        env.close()


def train(env, args):
    rng = np.random.default_rng(args.seed)
    evolver = Evolver(seed=int(rng.integers(2**32)))
    # Use the same evaluation conditions for every genome and generation.
    episode_seeds = [int(seed) for seed in rng.integers(2**32, size=args.episodes)]
    input_count = env.observation_space.shape[0]
    output_count = int(env.action_space.n)
    population = [
        evolver.encode(create_network(input_count, args.hidden, output_count, args.malleability, rng))
        for _ in range(args.population)
    ]
    survivor_count = math.ceil(args.population * args.top_percent / 100)
    history = []

    # One task per child gives every player its own process. Spawn is portable
    # and avoids inheriting the parent's Gymnasium environment.
    with mp.get_context("spawn").Pool(args.processes, maxtasksperchild=1) as pool:
        return evolve_population(pool, population, evolver, rng, episode_seeds, survivor_count, history, args)


def evolve_population(pool, population, evolver, rng, episode_seeds, survivor_count, history, args):
    for generation in range(1, args.generations + 1):
        scores = pool.map(score_player, ((genome, episode_seeds) for genome in population), chunksize=1)
        ranked = sorted(range(args.population), key=scores.__getitem__, reverse=True)
        history.append((generation, scores[ranked[0]], float(np.mean(scores))))
        print(f"Generation {generation}/{args.generations} | "
              f"best {scores[ranked[0]]:.2f} | mean {np.mean(scores):.2f}", flush=True)
        if generation == args.generations:
            winners = [(scores[index], population[index]) for index in ranked[:10]]
            return history, winners

        survivors = [population[index] for index in ranked[:survivor_count]]
        population = survivors.copy()
        while len(population) < args.population:
            child = survivors[0]
            if survivor_count > 1:
                first, second = rng.choice(survivor_count, size=2, replace=False)
                child = evolver.crossover(survivors[first], survivors[second])
            population.append(evolver.mutate(child, rate=args.mutation_rate, scale=args.mutation_scale))


def save_report(report_dir, history, winners):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    report_dir.mkdir()
    winners_dir = report_dir / "winners"
    winners_dir.mkdir()
    with (winners_dir / "scores.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("rank", "mean_episode_reward", "genome"))
        for rank, (score, genome) in enumerate(winners, 1):
            name = f"rank_{rank:02d}.bin"
            (winners_dir / name).write_bytes(genome)
            writer.writerow((rank, score, name))
    with (report_dir / "performance.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("generation", "best_fitness", "population_mean_fitness"))
        writer.writerows(history)

    generations, best, mean = zip(*history)
    figure = Figure(figsize=(9, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.plot(generations, best, label="Best genome")
    axes.plot(generations, mean, label="Population mean")
    axes.set(title="LunarLander evolutionary training", xlabel="Generation",
             ylabel="Mean episode reward")
    axes.grid(alpha=0.25)
    axes.legend()
    figure.savefig(report_dir / "performance.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--population", type=int, default=100, help="Number of players per generation (default: 100)")
    parser.add_argument("--generations", type=int, default=10, help="Number of generations to evaluate")
    parser.add_argument("--top-percent", type=float, default=20, help="Percent of genomes retained (rounded up)")
    parser.add_argument("--episodes", type=int, default=1, help="Episodes per genome, averaged for fitness")
    parser.add_argument("--processes", type=int, default=6, help="Maximum concurrent player processes (default: 6)")
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--malleability", type=float, default=0.01)
    parser.add_argument("--mutation-rate", type=float, default=0.05)
    parser.add_argument("--mutation-scale", type=float, default=0.1)
    parser.add_argument("--seed", type=int)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path, help="New genome file under Data (default: best_lunar_lander.bin)")
    destination.add_argument("--report-dir", type=Path, help="New report directory under Data")
    args = parser.parse_args()

    if args.population < 1:
        parser.error("population must be positive")
    if args.processes < 1:
        parser.error("processes must be positive")
    if args.generations < 1 or args.episodes < 1 or args.hidden < 0:
        parser.error("generations and episodes must be positive and hidden must be nonnegative")
    if not 0 < args.top_percent <= 100:
        parser.error("top-percent must be in (0, 100]")
    if not 0 <= args.malleability <= 1 or not 0 <= args.mutation_rate <= 1:
        parser.error("malleability and mutation-rate must be in [0, 1]")
    if not math.isfinite(args.mutation_scale) or args.mutation_scale < 0:
        parser.error("mutation-scale must be finite and nonnegative")
    if args.seed is not None and args.seed < 0:
        parser.error("seed must be nonnegative")
    data_dir = DATA_DIR.resolve()
    output = (data_dir / (args.report_dir or args.output or "best_lunar_lander.bin")).resolve()
    if data_dir not in output.parents:
        parser.error(f"output must be inside {data_dir}")
    if output.exists():
        parser.error(f"output already exists: {output}")
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        parser.error(str(error))

    try:
        import gymnasium as gym

        env = gym.make("LunarLander-v3")
    except ImportError:
        parser.error('install the LunarLander dependencies with python -m pip install "gymnasium[box2d]"')
    except gym.error.DependencyNotInstalled as error:
        parser.error(str(error))

    try:
        history, winners = train(env, args)
    finally:
        env.close()
    try:
        if args.report_dir:
            save_report(output, history, winners)
        else:
            with output.open("xb") as file:
                file.write(winners[0][1])
    except OSError as error:
        parser.error(str(error))
    print(f"Saved training results to {output}")


if __name__ == "__main__":
    main()
