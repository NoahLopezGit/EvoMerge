import random
import threading
import time

from players.gridworld_players.drivers.player_client import PlayerClient

DEBUG = True

def run_player(player_name: str, move_interval: float = 0.2) -> None:
    """
    Runs one player until its interface reports:
    {"game_state": "game over"}
    """
    player = PlayerClient(player_name)

    try:
        while True:
            direction = random.choice(player.directions)

            try:
                move_response = player.move(direction)
                
                if DEBUG: print(f"[{player_name}] Move: {move_response}", flush=True)

                time.sleep(move_interval)

                interface = player.get_player_interface()
                if DEBUG: print(f"[{player_name}] Interface: {interface}", flush=True)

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
                time.sleep(1)

    finally:
        print(f"[{player_name}] Process cleanup completed.", flush=True)


def main() -> None:
    num_instances = 4
    threads: list[threading.Thread] = []

    for index in range(num_instances):
        player_name = f"ROB{index}"

        thread = threading.Thread(
            target=run_player,
            args=(player_name,),
            name=f"player-{player_name}",
        )
        thread.start()
        threads.append(thread)

    # Wait for every player thread to finish.
    for thread in threads:
        thread.join()

    print("All player threads have ended.", flush=True)


if __name__ == "__main__":
    main()