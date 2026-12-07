"""Run the reference sequence-memory evolutionary experiment."""
import argparse
from games.sequence_memory.game import Config, run_generations
from players.sequence_memory.driver import RecurrentDriver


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
    args = parser.parse_args()
    config = Config(args.indicators, args.trials, args.passes, args.timeout_factor,
                    args.population, args.parents)
    driver = RecurrentDriver(args.indicators, args.hidden, args.mutation_rate,
                             args.mutation_scale, args.seed)
    def report_generation(number, ranked):
        best = ranked[0][1]
        print(f"Generation {number}: best level {best.level}, {best.passes}/{config.trials} passes", flush=True)

    run_generations(driver, config, args.generations, args.seed, on_generation=report_generation)


if __name__ == "__main__":
    main()
