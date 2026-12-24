import multiprocessing as mp
from players.gridworld_players.drivers.basic_evo_model import play_game
import time

def main():
    max_players = 100
    active_players = []

    while True:
        still_active = []

        for player in active_players:
            if player.is_alive():
                still_active.append(player)
            else:
                player.join()
                print(
                    f"Process {player.pid}: "
                    f"exitcode={player.exitcode}"
                )

        active_players = still_active

        while len(active_players) < max_players:
            player = mp.Process(target=play_game)
            player.start()
            active_players.append(player)

        time.sleep(0.1)


if __name__ == "__main__":
    main()