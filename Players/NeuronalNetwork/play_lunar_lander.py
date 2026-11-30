"""Watch saved NeuronalNetwork genomes play one LunarLander episode each.

Run from the repository root.

Play one saved winner, or watch the whole winners folder in a grid.

    python -m Players.NeuronalNetwork.play_lunar_lander Data/lunar_lander_run/winners/rank_01.bin
    python -m Players.NeuronalNetwork.play_lunar_lander Data/lunar_lander_run/winners --parallel
"""

import argparse
from contextlib import ExitStack
import math
from pathlib import Path

from .modules.evolver import Evolver


def load_genomes(paths, seed):
    for path in paths:
        if not path.is_dir():
            yield path, Evolver.decode(path.read_bytes(), seed=seed)
            continue

        found = False
        for candidate in sorted(path.iterdir()):
            if not candidate.is_file():
                continue
            try:
                network = Evolver.decode(candidate.read_bytes(), seed=seed)
            except ValueError:
                continue
            found = True
            yield candidate, network
        if not found:
            raise ValueError(f"No valid genomes found in {path}")


def wait_for_close(pygame):
    while pygame.event.wait().type != pygame.QUIT:
        pass


def play_parallel(genomes, seed, gym, pygame):
    with ExitStack() as resources:
        pygame.display.init()
        resources.callback(pygame.display.quit)
        pygame.font.init()
        resources.callback(pygame.font.quit)
        episodes = []
        for path, network in genomes:
            env = gym.make("LunarLander-v3", render_mode="rgb_array")
            resources.callback(env.close)
            observation, _ = env.reset(seed=seed)
            episodes.append((path, network, env, observation))

        columns = math.ceil(math.sqrt(len(episodes)))
        rows = math.ceil(len(episodes) / columns)
        desktop_width, desktop_height = pygame.display.get_desktop_sizes()[0]
        frame = episodes[0][2].render()
        frame_height, frame_width = frame.shape[:2]
        label_height = 24
        scale = min(1, desktop_width * 0.9 / (columns * frame_width),
                    (desktop_height * 0.85 / rows - label_height) / frame_height)
        width = max(1, int(frame_width * scale))
        height = max(1, int(frame_height * scale))
        tile_height = height + label_height
        screen = pygame.display.set_mode((columns * width, rows * tile_height))
        pygame.display.set_caption("LunarLander | Parallel playback")
        screen.fill((25, 25, 30))
        font = pygame.font.Font(None, 19)
        clock = pygame.time.Clock()
        fps = episodes[0][2].metadata["render_fps"]
        rewards = [0.0] * len(episodes)
        active = list(range(len(episodes)))
        while active:
            if pygame.event.get(pygame.QUIT):
                return
            next_active = []
            for index in active:
                path, network, env, observation = episodes[index]
                action = int(network.step(observation).argmax())
                observation, reward, terminated, truncated, _ = env.step(action)
                rewards[index] += reward
                done = terminated or truncated
                if done:
                    print(f"{path.name} | Episode reward {rewards[index]:.2f}", flush=True)
                else:
                    episodes[index] = (path, network, env, observation)
                    next_active.append(index)

                x = index % columns * width
                y = index // columns * tile_height
                surface = pygame.surfarray.make_surface(env.render().swapaxes(0, 1))
                screen.blit(pygame.transform.scale(surface, (width, height)), (x, y))
                label = f"{path.name} | {rewards[index]:.2f}" + (" | Done" if done else "")
                screen.fill((25, 25, 30), (x, y + height, width, label_height))
                text = font.render(label, True, (240, 240, 240))
                screen.blit(text, (x + 4, y + height + 4), (0, 0, max(0, width - 8), label_height))
            pygame.display.flip()
            active = next_active
            clock.tick(fps)
        wait_for_close(pygame)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="Genome files or folders of genomes")
    parser.add_argument("--seed", type=int, help="Seed for the environment and network")
    parser.add_argument("--parallel", action="store_true", help="Show all genomes in a tiled window")
    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error("seed must be nonnegative")

    try:
        genomes = list(load_genomes(args.paths, args.seed))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    try:
        import gymnasium as gym
        import pygame
    except ImportError:
        parser.error('install the LunarLander dependencies with python -m pip install "gymnasium[box2d]"')

    try:
        env = gym.make("LunarLander-v3", render_mode=None if args.parallel else "human")
    except gym.error.DependencyNotInstalled as error:
        parser.error(str(error))

    try:
        for path, network in genomes:
            genes = network.genome_parameters
            if (genes["input_count"] != env.observation_space.shape[0]
                    or genes["output_count"] != env.action_space.n):
                parser.error(f"{path} must have 8 inputs and 4 outputs for LunarLander")

        if args.parallel:
            play_parallel(genomes, args.seed, gym, pygame)
            return

        for index, (path, network) in enumerate(genomes, 1):
            label = f"[{index}/{len(genomes)}] {path.name}"
            print(f"Playing {label}", flush=True)
            observation, _ = env.reset(seed=args.seed)
            pygame.display.set_caption(f"LunarLander | {label}")
            reward_total = 0.0
            while True:
                if pygame.event.get(pygame.QUIT):
                    print(f"{label} | Window closed. Reward so far {reward_total:.2f}")
                    return
                action = int(network.step(observation).argmax())
                observation, reward, terminated, truncated, _ = env.step(action)
                reward_total += reward
                if terminated or truncated:
                    print(f"{label} | Episode reward {reward_total:.2f}", flush=True)
                    break
        wait_for_close(pygame)
    finally:
        env.close()


if __name__ == "__main__":
    main()
