from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel
from typing import Optional
from uuid import uuid4

from world import World
from schemas import SignUpRequest, PlayerRequest, Action


class Server(): # TODO
    def __init__(self):
        self.lobbies = {}
        self.player_queue = []
        # player is ? 

    def add_player_to_queue(self, sign_up_request):
        player = PlayerRequest(sign_up_request.name)
        self.player_queue.append(player)
    
    def add_player_to_world(self, player: PlayerRequest, world: World):
        world.add_player(player)

    def create_world(self):
        world_id = uuid4()
        self.lobbies[world_id] = World(world_id)
        

    def update_loop():
        return
        # continually checks running games, handle running game
        # continually checks player queue and adds player to open lobbies, creates new lobby up 
    # inherets world and handles queue?

    # init - 
    # handles player queue
    # starts games
    # handles ended games?
    # saves game states to db


worlds = {}
for _ in range(10):
    world_id = str(uuid4())
    worlds[world_id] = World(world_id)

app = FastAPI()

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.get("/get_worlds")
def get_worlds():
    world_info_list = {}
    for world_id, world in worlds.items():
        world_info_list[world_id] = {
            "world_id": world.world_id,
            "status": "Running" if world.running else "Stopped",
            "players": len(world.players)
        }
    return world_info_list

@app.get("/get_world_state") # have to include queyr params like so, GET /get_world_state?world_id=3959d47a-f872-49b0-a8a1-8d1529c57f73
def get_world_state(world_id: str):
    return {"world_state": worlds[world_id].get_world_state()}

@app.get("/get_player_state") # have to include query params like so, GET /get_player_state?world_id=3959d47a-f872-49b0-a8a1-8d1529c57f73&player_id=a27a54bd-52cc-4041-9aca-b04fe5ea932f
def get_player_state(world_id: str, player_id: str):
    return worlds[world_id].get_player_interface(player_id)

@app.post("/queue_action")
def queue_action(action: Action):
    action_successful = worlds[action.world_id].queue_action(action)
    return {"status":"success" if action_successful else "failure"}

@app.post("/queue_game")
def queue_game(sign_up_request: SignUpRequest):
    for world in worlds.values():
        if not world.running:
            player_id = world.add_player(sign_up_request)
            return {"status":"success", "world_id": world.world_id, "player_id": player_id}
    return {"status":"failed", "msg":"could not join world"}

if __name__=="__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
