"""Run the reference sequence-memory evolutionary experiment."""
import argparse
import csv
import json
from pathlib import Path
import secrets
from contextlib import ExitStack
from games.sequence_memory.game import Config, run_generations
from players.sequence_memory.drivers.driver import RecurrentDriver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--parents", type=int, default=4)
    parser.add_argument("--indicators", type=int, default=2)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--timeout-factor", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--mutation-rate", type=float, default=0.1)
    parser.add_argument("--mutation-scale", type=float, default=0.3)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--vectorized", action="store_true",
                        help="Use NumPy for genome sampling (different seeded random stream)")
    parser.add_argument("--output", type=Path, help="New directory for experiment results")
    args = parser.parse_args()
    if args.output and args.seed is None:
        args.seed = secrets.randbits(53)
    config = Config(args.indicators, args.trials, args.passes, args.timeout_factor,
                    args.population, args.parents)
    driver = RecurrentDriver(args.indicators, args.hidden, args.mutation_rate,
                             args.mutation_scale, args.seed, vectorized=args.vectorized)
    with ExitStack() as stack:
        if args.output:
            args.output.mkdir(parents=True)
            (args.output / "config.json").write_text(json.dumps(
                dict(vars(args), activation="leaky_tanh", hidden_bound=driver.hidden_bound,
                     output_bound=driver.output_bound), default=str, indent=2))
            scores = stack.enter_context((args.output / "scores.csv").open("w", newline=""))
            writer = csv.writer(scores)
            writer.writerow(["generation", "rank", "player_id", "level", "passes",
                             "failures", "total_passes", "total_failures"])
        record = (0, 0)

        def report_generation(number, ranked):
            nonlocal record
            champion, best = ranked[0]
            if args.output:
                for rank, (pid, result) in enumerate(ranked, 1):
                    writer.writerow([number, rank, pid, result.level, result.passes,
                                     result.failures, result.total_passes, result.total_failures])
                scores.flush()
                if (best.level, best.passes) > record:
                    record = (best.level, best.passes)
                    snapshot = dict(generation=number, player_id=champion, **vars(best),
                                    update_rates=driver.update_rates[champion].tolist(),
                                    weights=[list(row) for row in driver.players[champion][0]])
                    (args.output / "best.json").write_text(json.dumps(snapshot, indent=2))
            print(f"Generation {number}: best level {best.level}, {best.passes}/{config.trials} passes", flush=True)

        run_generations(driver, config, args.generations, args.seed, on_generation=report_generation)


if __name__ == "__main__":
    main()
