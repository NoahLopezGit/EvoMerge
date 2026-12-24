from players.gridworld_players.drivers.basic_evo_model import play_game
from pathlib import Path
import time
from multiprocessing import Process, Queue

def main():
    brain_fp = Path(r"D:\MyProjects\EvoMerge\Players\brains\42_e5fab9f3-2aee-44fb-bc6f-03688dd95068.csv")
    result_queue = Queue()

    max_players = 10
    active_players = []

    while True:
        still_active = []

        for player in active_players:
            if player.is_alive():
                still_active.append(player)
            else:
                player.join()
                score = result_queue.get()
                print(score)
                print(
                    f"Process {player.pid}: "
                    f"exitcode={player.exitcode}"
                )

        active_players = still_active

        while len(active_players) < max_players:
            player = Process(target=play_game, args=(result_queue,), kwargs={"brain_fp":str(brain_fp), "save_brain":False})
            player.start()
            active_players.append(player)

        time.sleep(0.1)

if __name__ == "__main__":
    main()