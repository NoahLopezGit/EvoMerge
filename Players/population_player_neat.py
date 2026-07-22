from __future__ import annotations

import itertools
import math
import os
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Sequence

import neat

from player_client import PlayerClient


# ---------------------------------------------------------------------------
# Training settings
# ---------------------------------------------------------------------------

DEBUG = False

POPULATION_SIZE = 100
MAX_CONCURRENT_LOBBIES = 10
PLAYERS_PER_LOBBY = 10
NUM_GENERATIONS = 500

MOVE_INTERVAL = 0.2
INTERFACE_POLL_INTERVAL = 0.1

# A lobby starts after five seconds when it contains at least one player.
LOBBY_START_TIMEOUT = 10.0

MAX_EPISODE_STEPS = 10_000
REQUEST_RETRY_DELAY = 0.5
MAX_CONSECUTIVE_REQUEST_FAILURES = 10

ENERGY_TIE_BREAKER_WEIGHT = 0.001

VISION_ROWS = 10
VISION_COLUMNS = 10
VISION_INPUTS = VISION_ROWS * VISION_COLUMNS

# Inputs:
#   100 vision cells
#   1 normalized energy value
NUM_NETWORK_INPUTS = 101

# up, down, left, right
NUM_NETWORK_OUTPUTS = 4

_player_number_counter = itertools.count()
_player_number_lock = threading.Lock()

_generation_number = 0


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def next_player_name(
    generation: int,
    genome_id: int,
) -> str:
    with _player_number_lock:
        unique_number = next(_player_number_counter)

    return (
        f"NEAT_G{generation}_"
        f"GENOME{genome_id}_"
        f"PLAYER{unique_number}"
    )


def is_game_over(interface: Any) -> bool:
    return (
        isinstance(interface, dict)
        and interface.get("game_state") == "game over"
    )


def is_running(interface: Any) -> bool:
    return (
        isinstance(interface, dict)
        and interface.get("game_state") == "running"
    )


def get_age(interface: Any) -> float:
    if not isinstance(interface, dict):
        return 0.0

    try:
        return max(0.0, float(interface.get("age", 0)))
    except (TypeError, ValueError):
        return 0.0


def get_energy(interface: Any) -> float:
    if not isinstance(interface, dict):
        return 0.0

    try:
        return max(0.0, float(interface.get("energy", 0)))
    except (TypeError, ValueError):
        return 0.0


def normalize_energy(value: Any) -> float:
    try:
        energy = float(value)
    except (TypeError, ValueError):
        return 0.0

    return max(0.0, min(energy / 100.0, 1.0))


def normalize_vision_cell(value: Any) -> float:
    """
    Convert a vision value into a neural-network input.

    Assumptions based on the supplied examples:
        0     -> empty space
        1     -> terrain/object
        >=100 -> this player

    Unknown values are compressed with tanh.
    """
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return 0.0

    if numeric_value == 0.0:
        return 0.0

    if numeric_value == 1.0:
        return 1.0

    # Player markers have included 101 and 109.
    if numeric_value >= 100.0:
        return -1.0

    return math.tanh(numeric_value / 10.0)


def interface_to_inputs(
    interface: dict[str, Any],
) -> list[float]:
    vision = interface.get("vision")

    if not isinstance(vision, list):
        raise ValueError("Interface does not contain a vision list.")

    if len(vision) != VISION_ROWS:
        raise ValueError(
            f"Expected {VISION_ROWS} vision rows, "
            f"received {len(vision)}."
        )

    inputs: list[float] = []

    for row_number, row in enumerate(vision):
        if not isinstance(row, list):
            raise ValueError(
                f"Vision row {row_number} is not a list."
            )

        if len(row) != VISION_COLUMNS:
            raise ValueError(
                f"Vision row {row_number} contains {len(row)} "
                f"values; expected {VISION_COLUMNS}."
            )

        inputs.extend(
            normalize_vision_cell(value)
            for value in row
        )

    inputs.append(
        normalize_energy(interface.get("energy", 0))
    )

    if len(inputs) != NUM_NETWORK_INPUTS:
        raise RuntimeError(
            f"Generated {len(inputs)} inputs; "
            f"expected {NUM_NETWORK_INPUTS}."
        )

    return inputs


def select_direction(
    network: neat.nn.RecurrentNetwork,
    interface: dict[str, Any],
    directions: Sequence[str],
) -> str:
    expected_directions = [
        "up",
        "down",
        "left",
        "right",
    ]

    if list(directions) != expected_directions:
        raise ValueError(
            "Unexpected PlayerClient.directions ordering. "
            f"Expected {expected_directions}, got {directions}."
        )

    inputs = interface_to_inputs(interface)
    outputs = network.activate(inputs)

    if len(outputs) != NUM_NETWORK_OUTPUTS:
        raise RuntimeError(
            f"Network returned {len(outputs)} outputs; "
            f"expected {NUM_NETWORK_OUTPUTS}."
        )

    selected_output = max(
        range(len(outputs)),
        key=lambda index: outputs[index],
    )

    return directions[selected_output]


# ---------------------------------------------------------------------------
# Lobby creation
# ---------------------------------------------------------------------------

def create_player(
    generation: int,
    genome_id: int,
) -> PlayerClient:
    player_name = next_player_name(
        generation,
        genome_id,
    )

    return PlayerClient(player_name)


def create_lobby_players(
    genome_batch: list[tuple[int, neat.DefaultGenome]],
    generation: int,
) -> dict[int, PlayerClient]:
    """
    Queue one batch of genomes concurrently.

    Because the server groups players into lobbies of 10, these queue
    requests should happen as close together as possible.
    """
    players: dict[int, PlayerClient] = {}

    with ThreadPoolExecutor(
        max_workers=len(genome_batch),
        thread_name_prefix=f"queue-generation-{generation}",
    ) as executor:
        future_to_genome_id = {
            executor.submit(
                create_player,
                generation,
                genome_id,
            ): genome_id
            for genome_id, _ in genome_batch
        }

        for future in as_completed(future_to_genome_id):
            genome_id = future_to_genome_id[future]

            try:
                players[genome_id] = future.result()
            except Exception as error:
                print(
                    f"[generation={generation}] "
                    f"genome={genome_id} queue failed: {error}",
                    flush=True,
                )

    return players


def verify_lobby_assignment(
    players: dict[int, PlayerClient],
) -> str | None:
    """
    Verify that all successfully queued players entered the same lobby.

    This is useful for detecting interference from unrelated clients
    queueing against the same server.
    """
    lobby_ids = {
        player.lobby_id
        for player in players.values()
    }

    if not lobby_ids:
        return None

    if len(lobby_ids) != 1:
        print(
            "WARNING: The genome batch was split across multiple "
            f"lobbies: {sorted(lobby_ids)}",
            flush=True,
        )
        return None

    return next(iter(lobby_ids))


# ---------------------------------------------------------------------------
# Individual player evaluation
# ---------------------------------------------------------------------------

def wait_for_game_start(
    player: PlayerClient,
) -> dict[str, Any]:
    """
    Poll until the lobby starts or the startup timeout is reached.

    This supports possible waiting-state responses that do not yet
    contain age, energy, location, or vision.
    """
    deadline = time.monotonic() + LOBBY_START_TIMEOUT
    last_interface: Any = None

    while time.monotonic() < deadline:
        try:
            last_interface = player.get_player_interface()
        except Exception as error:
            if DEBUG:
                print(
                    f"[{player.name}] Waiting request failed: {error}",
                    flush=True,
                )

            time.sleep(REQUEST_RETRY_DELAY)
            continue

        if is_running(last_interface):
            return last_interface

        if is_game_over(last_interface):
            return last_interface

        if DEBUG:
            print(
                f"[{player.name}] Waiting for lobby: "
                f"{last_interface}",
                flush=True,
            )

        time.sleep(INTERFACE_POLL_INTERVAL)

    raise TimeoutError(
        f"{player.name} did not enter a running game within "
        f"{LOBBY_START_TIMEOUT} seconds. "
        f"Last interface: {last_interface!r}"
    )


def run_genome_player(
    genome_id: int,
    genome: neat.DefaultGenome,
    config: neat.Config,
    player: PlayerClient,
    generation: int,
) -> float:
    """
    Run one genome inside its assigned multiplayer lobby.

    Fitness is primarily maximum age. Energy is only a small
    tie-breaker.
    """
    maximum_age = 0.0
    final_energy = 0.0
    consecutive_failures = 0

    try:
        network = neat.nn.RecurrentNetwork.create(
            genome,
            config,
        )
        network.reset()

        interface = wait_for_game_start(player)

        if is_game_over(interface):
            return 0.0

        for step in range(MAX_EPISODE_STEPS):
            if is_game_over(interface):
                break

            if not is_running(interface):
                raise RuntimeError(
                    f"Unexpected player interface: {interface!r}"
                )

            maximum_age = max(
                maximum_age,
                get_age(interface),
            )
            final_energy = get_energy(interface)

            direction = select_direction(
                network,
                interface,
                player.directions,
            )

            try:
                move_response = player.move(direction)
                consecutive_failures = 0
            except Exception as error:
                consecutive_failures += 1

                print(
                    f"[{player.name}] Move request failed "
                    f"({consecutive_failures}/"
                    f"{MAX_CONSECUTIVE_REQUEST_FAILURES}): "
                    f"{error}",
                    flush=True,
                )

                if (
                    consecutive_failures
                    >= MAX_CONSECUTIVE_REQUEST_FAILURES
                ):
                    raise RuntimeError(
                        "Too many consecutive request failures."
                    ) from error

                time.sleep(REQUEST_RETRY_DELAY)

                try:
                    interface = player.get_player_interface()
                except Exception:
                    pass

                continue

            if DEBUG:
                print(
                    f"[{player.name}] "
                    f"step={step} "
                    f"age={maximum_age:.0f} "
                    f"energy={final_energy:.0f} "
                    f"direction={direction} "
                    f"response={move_response}",
                    flush=True,
                )

            time.sleep(MOVE_INTERVAL)

            try:
                interface = player.get_player_interface()
                consecutive_failures = 0
            except Exception as error:
                consecutive_failures += 1

                print(
                    f"[{player.name}] State request failed "
                    f"({consecutive_failures}/"
                    f"{MAX_CONSECUTIVE_REQUEST_FAILURES}): "
                    f"{error}",
                    flush=True,
                )

                if (
                    consecutive_failures
                    >= MAX_CONSECUTIVE_REQUEST_FAILURES
                ):
                    raise RuntimeError(
                        "Too many consecutive request failures."
                    ) from error

                time.sleep(REQUEST_RETRY_DELAY)

        fitness = (
            maximum_age
            + ENERGY_TIE_BREAKER_WEIGHT
            * normalize_energy(final_energy)
        )

        print(
            f"[generation={generation}] "
            f"genome={genome_id} "
            f"player={player.name} "
            f"lobby={player.lobby_id} "
            f"age={maximum_age:.0f} "
            f"energy={final_energy:.0f} "
            f"fitness={fitness:.4f}",
            flush=True,
        )

        return float(fitness)

    except Exception as error:
        print(
            f"[generation={generation}] "
            f"genome={genome_id} "
            f"player={player.name} "
            f"lobby={player.lobby_id} "
            f"evaluation failed: {error}",
            flush=True,
        )

        return 0.0


# ---------------------------------------------------------------------------
# Lobby evaluation
# ---------------------------------------------------------------------------

def evaluate_lobby_batch(
    genome_batch: list[tuple[int, neat.DefaultGenome]],
    config: neat.Config,
    generation: int,
    batch_number: int,
) -> None:
    """
    Queue and evaluate one lobby containing up to 10 genomes.
    """
    players = create_lobby_players(
        genome_batch,
        generation,
    )

    lobby_id = verify_lobby_assignment(players)

    print(
        f"[generation={generation}] "
        f"batch={batch_number} "
        f"queued={len(players)}/{len(genome_batch)} "
        f"lobby={lobby_id}",
        flush=True,
    )

    # Genomes whose PlayerClient creation failed receive zero fitness.
    for genome_id, genome in genome_batch:
        if genome_id not in players:
            genome.fitness = 0.0

    runnable_genomes = [
        (genome_id, genome)
        for genome_id, genome in genome_batch
        if genome_id in players
    ]

    if not runnable_genomes:
        return

    # All players in the lobby must act concurrently.
    with ThreadPoolExecutor(
        max_workers=len(runnable_genomes),
        thread_name_prefix=(
            f"play-generation-{generation}-"
            f"batch-{batch_number}"
        ),
    ) as executor:
        future_to_genome = {
            executor.submit(
                run_genome_player,
                genome_id,
                genome,
                config,
                players[genome_id],
                generation,
            ): (genome_id, genome)
            for genome_id, genome in runnable_genomes
        }

        for future in as_completed(future_to_genome):
            genome_id, genome = future_to_genome[future]

            try:
                genome.fitness = float(future.result())
            except Exception as error:
                print(
                    f"Genome {genome_id} produced an unhandled "
                    f"error: {error}",
                    flush=True,
                )
                genome.fitness = 0.0


def split_into_lobby_batches(
    genomes: list[tuple[int, neat.DefaultGenome]],
) -> list[list[tuple[int, neat.DefaultGenome]]]:
    return [
        genomes[index:index + PLAYERS_PER_LOBBY]
        for index in range(
            0,
            len(genomes),
            PLAYERS_PER_LOBBY,
        )
    ]


def evaluate_genomes(
    genomes: list[tuple[int, neat.DefaultGenome]],
    config: neat.Config,
) -> None:
    """
    Evaluate one NEAT generation.

    Several lobby batches are queued and played concurrently. Each lobby
    contains up to PLAYERS_PER_LOBBY genomes.
    """
    global _generation_number

    generation = _generation_number
    _generation_number += 1

    print(
        f"\nEvaluating generation {generation} "
        f"with {len(genomes)} genomes.",
        flush=True,
    )

    for _, genome in genomes:
        genome.fitness = 0.0

    batches = split_into_lobby_batches(genomes)

    worker_count = min(
        MAX_CONCURRENT_LOBBIES,
        len(batches),
    )

    with ThreadPoolExecutor(
        max_workers=worker_count,
        thread_name_prefix=f"lobby-generation-{generation}",
    ) as executor:
        future_to_batch = {
            executor.submit(
                evaluate_lobby_batch,
                genome_batch,
                config,
                generation,
                batch_number,
            ): batch_number
            for batch_number, genome_batch in enumerate(batches)
        }

        for future in as_completed(future_to_batch):
            batch_number = future_to_batch[future]

            try:
                future.result()
            except Exception as error:
                print(
                    f"[generation={generation}] "
                    f"lobby batch={batch_number} failed: {error}",
                    flush=True,
                )

                # Ensure failed batch genomes receive a valid fitness.
                for _, genome in batches[batch_number]:
                    genome.fitness = 0.0


# ---------------------------------------------------------------------------
# NEAT setup
# ---------------------------------------------------------------------------

def build_config() -> neat.Config:
    config_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "neat_config.ini",
    )

    return neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_path,
    )


def main() -> None:
    if POPULATION_SIZE % PLAYERS_PER_LOBBY != 0:
        raise ValueError(
            "POPULATION_SIZE should be divisible by "
            f"PLAYERS_PER_LOBBY. Got {POPULATION_SIZE} and "
            f"{PLAYERS_PER_LOBBY}."
        )

    config = build_config()

    if config.pop_size != POPULATION_SIZE:
        raise ValueError(
            f"Python POPULATION_SIZE is {POPULATION_SIZE}, but "
            f"the NEAT config pop_size is {config.pop_size}."
        )

    if config.genome_config.num_inputs != NUM_NETWORK_INPUTS:
        raise ValueError(
            f"Python expects {NUM_NETWORK_INPUTS} inputs, but "
            "neat_config.ini specifies "
            f"{config.genome_config.num_inputs}."
        )

    if config.genome_config.num_outputs != NUM_NETWORK_OUTPUTS:
        raise ValueError(
            f"Python expects {NUM_NETWORK_OUTPUTS} outputs, but "
            "neat_config.ini specifies "
            f"{config.genome_config.num_outputs}."
        )

    population = neat.Population(config)

    population.add_reporter(
        neat.StdOutReporter(show_species_detail=True)
    )

    statistics = neat.StatisticsReporter()
    population.add_reporter(statistics)

    population.add_reporter(
        neat.Checkpointer(
            generation_interval=10,
            filename_prefix="neat-checkpoint-",
        )
    )

    try:
        winner = population.run(
            evaluate_genomes,
            NUM_GENERATIONS,
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted.", flush=True)
        return

    with open("winner_genome.pkl", "wb") as winner_file:
        pickle.dump(winner, winner_file)

    print("\nTraining completed.", flush=True)
    print(f"Winner fitness: {winner.fitness}", flush=True)
    print("Saved winner to winner_genome.pkl", flush=True)


if __name__ == "__main__":
    main()