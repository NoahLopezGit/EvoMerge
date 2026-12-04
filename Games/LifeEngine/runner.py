"""Run a Life Engine simulation with a configurable driver."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import asdict
from importlib import import_module
from pathlib import Path

from .config import Config
from .driver import Driver, ForagerDriver, NeuralDriver, RandomDriver
from .world import Tick, World

DRIVERS = {"random": RandomDriver, "forager": ForagerDriver, "neural": NeuralDriver}


def load_driver(name: str) -> type[Driver]:
    if name in DRIVERS:
        return DRIVERS[name]
    module, separator, class_name = name.partition(":")
    if not separator or not module or not class_name:
        raise ValueError("driver must be random, forager, neural, or module:Class")
    driver_type = getattr(import_module(module), class_name)
    if not isinstance(driver_type, type) or not issubclass(driver_type, Driver):
        raise ValueError("custom driver must subclass Driver")
    return driver_type


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--driver", default="forager")
    rendering = parser.add_mutually_exclusive_group()
    rendering.add_argument("--render", action="store_true")
    rendering.add_argument(
        "--render-window", nargs=2, type=int, metavar=("X", "Y"),
        help="Render the first X ticks of every Y-tick interval",
    )
    parser.add_argument("--record", type=Path, help="Write metadata and ticks to a new JSONL file")
    args = parser.parse_args()
    if args.render_window:
        window, interval = args.render_window
        if not 1 <= window <= interval:
            parser.error("--render-window requires 1 <= X <= Y")

    try:
        config = Config.load(args.config)
        driver_type = load_driver(args.driver)
        world = World(config, driver_type(config.seed, config.vision_range, config.mutation_sigma))
        recording = args.record.open("x", encoding="utf-8") if args.record else nullcontext()
    except (OSError, ValueError, TypeError, KeyError, ImportError, AttributeError) as error:
        parser.error(str(error))

    tick = Tick(0, len(world.organisms), world.founders, (), {})
    total_births = 0
    with recording as output:
        if output is not None:
            print(json.dumps({
                "config": asdict(config),
                "driver": f"{driver_type.__module__}:{driver_type.__qualname__}",
                "driver_version": getattr(driver_type, "version", None),
            }), file=output)
            print(json.dumps(asdict(tick)), file=output)

        renderer = None
        if args.render or args.render_window:
            from .renderer import Renderer

            renderer = Renderer(world)
        for _ in range(config.ticks):
            if args.render and renderer is not None and not renderer.draw(world):
                renderer = None
            tick = world.step()
            if args.render_window and renderer is not None and (tick.tick - 1) % interval < window:
                if not renderer.draw(world):
                    renderer = None
            total_births += len(tick.births)
            if output is not None:
                print(json.dumps(asdict(tick)), file=output)
        if renderer is not None:
            if args.render:
                renderer.draw(world)
            renderer.plt.show(block=True)

    print(f"Tick {tick.tick}: population {tick.population}, {total_births} offspring born")


if __name__ == "__main__":
    main()
