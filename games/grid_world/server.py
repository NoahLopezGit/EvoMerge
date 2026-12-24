from fastapi import FastAPI
import uvicorn
import time
from uuid import uuid4

from games.grid_world.world import World
from games.grid_world.schemas import SignUpRequest, Action

from threading import Thread
from threading import Lock
import time

# lobbies
lobbies = {}
completed_lobbies = {}
lobbies_lock = Lock()

DEBUG = False
COMPLETED_LOBBY_TTL = 300  # retain status for 5 minutes

class Lobby():
    def __init__(self, on_game_finished, lobby_size=10):
        self.lobby_id = str(uuid4())
        self.lobby_size = lobby_size
        self.players = {}
        self.world = None
        self.on_game_finished = on_game_finished

        # main loop
        self.lobby_age = 0
        Thread(target=self.update_looby_loop, daemon=True).start()

    def start_game(self):
        print(f"Game Starting, Lobby: {self.lobby_id}, Players: {len(self.players)}/{self.lobby_size}")
        self.world = World(
            self.lobby_id, self.players, self.handle_game_finished
        )

    def handle_game_finished(self):
        self.on_game_finished(self.lobby_id)

    def is_full(self):
        return len(self.players) >= self.lobby_size

    def get_game_status(self):
        if self.world == None:
            return "Not Started"

        if not self.world.running and not self.world.game_over:
            return "Not Started"
        
        if self.world.running:
            return "Running"

        if not self.world.running and self.world.game_over:
            return "Game Over"
    
    def is_not_started(self):
        return self.get_game_status() == "Not Started"

    def is_running(self):
        return self.get_game_status() == "Running"

    def is_game_over(self):
        return self.get_game_status() == "Game Over"
    
    def add_player(self, sign_up_request):
        player_id = str(uuid4())
        self.players[player_id] = {
            "name":sign_up_request.name,
            "player_id":player_id,
        }
        return player_id

    def queue_action(self, action: Action):
        game_status = self.get_game_status()
        if game_status == "Not Started":
            return False
        elif game_status == "Game Over":
            return False
        elif game_status == "Running":
            return self.world.queue_action(action)
        else:
            return False
        
    def get_world_state(self):
        game_status = self.get_game_status()
        if game_status == "Not Started":
            return {"state":"not started"}
        elif game_status == "Game Over":
            return {"state":"game over"}
        elif game_status == "Running":
            return self.world.get_world_state()
        else:
            return {"state":"unknown"}

    def get_player_interface(self, player_id):
        if player_id not in self.players.keys():
            return {"error":"not a player"}
        
        game_status = self.get_game_status()
        if game_status == "Not Started":
            return {"game_state":"game not started"}
        elif game_status == "Game Over":
            return {"game_state":"game over"}
        elif game_status == "Running":
            return self.world.get_player_interface(player_id)
        else:
            return {"game_state":"unknown"}

    def update_looby_loop(self):
        while True:
            # start game conditions
            if len(self.players) > 9:
                self.start_game()
                break
            if self.lobby_age > 5 and self.players and self.is_not_started():
                self.start_game()
                break

            time.sleep(1)
            self.lobby_age += 1

def finish_lobby(lobby_id):
    with lobbies_lock:
        lobby = lobbies.pop(lobby_id, None)

        if lobby is None:
            return

        completed_lobbies[lobby_id] = {
            "state": "game over",
            "player_ids": set(lobby.players.keys()),
            "completed_at": time.time(),
        }

    # Release potentially large objects.
    if lobby.world is not None:
        # Call this if World owns threads, sockets, or other resources.
        # lobby.world.stop()
        lobby.world = None

    lobby.players.clear()

def cleanup_completed_lobbies():
    while True:
        time.sleep(60)
        cutoff = time.time() - COMPLETED_LOBBY_TTL

        with lobbies_lock:
            expired_ids = [
                lobby_id
                for lobby_id, record in completed_lobbies.items()
                if record["completed_at"] < cutoff
            ]

            for lobby_id in expired_ids:
                completed_lobbies.pop(lobby_id, None)


# app definitions
app = FastAPI()

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.get("/get_lobbies")
def get_lobbies():
    lobby_info_list = {}
    for lobby in lobbies.values():
        lobby_info_list[lobby.lobby_id] = {
            "lobby_id": lobby.lobby_id,
            "status": "Running" if lobby.is_running() else "Stopped",
            "players": len(lobby.players)
        }
    return lobby_info_list

@app.get("/get_world_state") # have to include query params like so, GET /get_world_state?world_id=3959d47a-f872-49b0-a8a1-8d1529c57f73
def get_world_state(lobby_id: str):
    with lobbies_lock:
        lobby = lobbies.get(lobby_id)

        if lobby is not None:
            return lobby.get_world_state()

        if lobby_id in completed_lobbies:
            return {
                "state": "game over",
                "lobby_id": lobby_id,
            }

    return {
        "status": "failure",
        "error": "lobby not found",
    }

@app.get("/get_player_state") # have to include query params like so, GET /get_player_state?world_id=3959d47a-f872-49b0-a8a1-8d1529c57f73&player_id=a27a54bd-52cc-4041-9aca-b04fe5ea932f
def get_player_state(lobby_id: str, player_id: str):
    with lobbies_lock:
        lobby = lobbies.get(lobby_id)

        if lobby is not None:
            return lobby.get_player_interface(player_id)

        completed = completed_lobbies.get(lobby_id)

        if completed is not None:
            if player_id not in completed["player_ids"]:
                return {
                    "status": "failure",
                    "error": "not a player",
                }

            return {
                "status": "success",
                "game_state": "game over",
                "lobby_id": lobby_id,
            }

    return {
        "status": "failure",
        "error": "lobby not found",
    }

@app.post("/queue_action")
def queue_action(action: Action):
    if action.lobby_id not in lobbies.keys():
        return {"status":"failure"}
    action_successful = lobbies[action.lobby_id].queue_action(action)
    return {"status":"success" if action_successful else "failure"}

@app.post("/queue_game")
def queue_game(sign_up_request: SignUpRequest):
    for lobby in lobbies.values():
        if not lobby.is_full() and lobby.is_not_started():
            player_id = lobby.add_player(sign_up_request)
            return {"status":"success", "lobby_id": lobby.lobby_id, "player_id": player_id}
     
    # if no available lobbies, create new lobby
    lobby = Lobby(on_game_finished=finish_lobby)
    lobbies[lobby.lobby_id] = lobby
    player_id = lobby.add_player(sign_up_request)
    print(f"Create new lobby {lobby.lobby_id}")
    return {"status":"success", "lobby_id": lobby.lobby_id, "player_id": player_id}

if __name__=="__main__":
    Thread(target=cleanup_completed_lobbies, daemon=True).start()
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info" if DEBUG else "error",
    )
