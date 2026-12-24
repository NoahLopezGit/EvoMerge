import random
import threading
import time

from players.gridworld_players.drivers.player_client import PlayerClient

DEBUG = True
NUM_INSTANCES = 100
MOVE_INTERVAL = 0.2
SUPERVISOR_INTERVAL = 0.1


def run_player(
    player_name: str,
    stop_event: threading.Event,
    move_interval: float = MOVE_INTERVAL,
) -> None:
    """
    Runs one player until:
    - Its interface reports {"game_state": "game over"}, or
    - The application is asked to stop.
    """
    try:
        player = PlayerClient(player_name)

        while not stop_event.is_set():
            direction = random.choice(player.directions)

            try:
                move_response = player.move(direction)

                if DEBUG:
                    print(
                        f"[{player_name}] Move: {move_response}",
                        flush=True,
                    )

                # Unlike time.sleep(), this exits early during shutdown.
                if stop_event.wait(move_interval):
                    return

                interface = player.get_player_interface()

                if DEBUG:
                    print(
                        f"[{player_name}] Interface: {interface}",
                        flush=True,
                    )

                if (
                    isinstance(interface, dict)
                    and interface.get("game_state") == "game over"
                ):
                    print(
                        f"[{player_name}] Game over. Player thread ended.",
                        flush=True,
                    )
                    return

            except Exception as error:
                print(
                    f"[{player_name}] Request failed: {error}",
                    flush=True,
                )

                # Retry after one second, unless shutting down.
                if stop_event.wait(1):
                    return

    except Exception as error:
        # This also handles failures while creating PlayerClient.
        print(
            f"[{player_name}] Player failed: {error}",
            flush=True,
        )

    finally:
        print(
            f"[{player_name}] Thread cleanup completed.",
            flush=True,
        )


def create_player_thread(
    player_number: int,
    stop_event: threading.Event,
) -> threading.Thread:
    player_name = f"ROB{player_number}"

    return threading.Thread(
        target=run_player,
        args=(player_name, stop_event),
        name=f"player-{player_name}",
    )


def main() -> None:
    stop_event = threading.Event()
    active_threads: list[threading.Thread] = []
    next_player_number = 0

    try:
        while not stop_event.is_set():
            # Remove players whose threads have finished.
            active_threads = [
                thread
                for thread in active_threads
                if thread.is_alive()
            ]

            # Create replacements until the desired number is running.
            while (
                len(active_threads) < NUM_INSTANCES
                and not stop_event.is_set()
            ):
                thread = create_player_thread(
                    next_player_number,
                    stop_event,
                )
                next_player_number += 1

                thread.start()
                active_threads.append(thread)

                print(
                    f"Started {thread.name}. "
                    f"Active players: {len(active_threads)}/{NUM_INSTANCES}",
                    flush=True,
                )

            stop_event.wait(SUPERVISOR_INTERVAL)

    except KeyboardInterrupt:
        print("\nStopping all players...", flush=True)
        stop_event.set()

    finally:
        stop_event.set()

        for thread in active_threads:
            thread.join()

        print("All player threads have ended.", flush=True)


if __name__ == "__main__":
    main()