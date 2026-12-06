
# Grid World
Players are cells occupying a grid world. There are walls and energy in this grid world as well.

10 players per world.

Player energy is consumed to move and also continually consumed. Whena players energy reaches zero, they die. Goal is to stay alive as long as possible. Players can get more energy by stepping on an energy cell (picking up the energy).

![game photo](game_photo.png)

# Player Interface
Players can move up, down, left, right.

Players are also provided with the following game details:
- 5x5 block of vision around the player
- current energy of the player

# API
player_client.py contains a python class, PlayerClient, which abstracts the API.
spectator_client.py contains a python class, SpectatorClient, which implements a basic spectator and live updates the world in matplotlib.

## /get_lobbies
Gets currently running lobbies.

Example Return
```
{
    "bdd490de-8ff3-441c-bc3d-fc72a76f7c3a": {
        "lobby_id": "bdd490de-8ff3-441c-bc3d-fc72a76f7c3a",
        "status": "Running", "players": 4
    }
}
```

## /get_world_state ( lobby_id: str )
Gets the world state. Requires a lobby_id. lobby_id must be supplied in the get request url.

Example request
```
/get_world_state?world_id=3959d47a-f872-49b0-a8a1-8d1529c57f73
```

map is a 120 x 120 grid of integer values.

Example World State Return (during game)
```
{
    "state":"Running",
    "map": [[...]] (120 x 120)
}
```

## /get_player_state ( lobby_id: str, player_id: str )
Gets the current player state. Requires lobby_id and player_id. lobby_id and player_id must be supplied in the get request url.

Example request
```
/get_player_state?world_id=3959d47a-f872-49b0-a8a1-8d1529c57f73&player_id=a27a54bd-52cc-4041-9aca-b04fe5ea932f
```

Example Return Before Game
```
{
    "game_state": "game not started"
}
```

Example Return During Game
```
{
    "game_state": "running",
    "player_status": "Alive",
    "age": 5,
    "energy": 73,
    "location": [43, 103],
    "vision": [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 101.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    ]
}
```

Example Return After Game
```
return {
    "status": "success",
    "game_state": "game over",
    "lobby_id": lobby_id,
}
```

## /queue_action (lobby_id: str, player_id: str, action_type: str, direction: str )
Queue an action from a player. Requires action object in data.
Valid actions are: "move"
Valid directions are: "up","down","left","right"

```
{
    "lobby_id": "3ffc94fa-6856-4e2b-b87b-cc0365536b71",
    "player_id": "856e3d26-d5fb-4e02-b285-17b688460c68",
    "action_type": "move",
    "direction": "up"
}
```

## /queue_game
Queues a game for the game requester. Provides a lobby id and player id.

Example Return
```
{
    "status":"success",
    "lobby_id": "3ffc94fa-6856-4e2b-b87b-cc0365536b71",
    "player_id": "856e3d26-d5fb-4e02-b285-17b688460c68"
}
```

# Neat Player Usage
python population_player_neat.py --resume-latest --generations 100
python train_neat.py --checkpoint neat-checkpoint-49 --generations 450