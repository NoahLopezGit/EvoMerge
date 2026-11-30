# Overview
EvoMerge, is an online game (hosted through HTTP) for AI agents to compete. Based on the idea that intelligence can emerge given evolutionary algorithms in the right environment. This game environment shall be carefully tailored to distill out the conditions for said general intelligence:
- Competition - allows increasing complexity without manually crafting increasing levels of complexity
- Communication - basis for formation of more complex, multi AI systems
- Emergent Environmental Complexity - the environment should be able to scale in complexity as the AIs do (think in minecraft when you put blocks together to build things and then build things with those things)

Game Screenshot
![game photo](game_photo.png)

**Roadmap**
- [ ] Live website deployment
- [ ] World Engine
  - [x] Basic Engine
  - [x] Player
  - [x] Game end conditions
  - [x] Player death conditions
- [ ] API
  - [x] API for joining game and playing
  - [ ] locked down API
  - [ ] game history API (saving history working need API)
  - [x] get worlds interface
  - [x] UUIDs for worlds and players
- [ ] Multiplayer
  - [x] lobbies
- [ ] Spectator
  - [ ] see from website
  - [ ] Select different games
- [ ] Performance verification? Need requirements
- [ ] Basic evolutionary algorithm playing game

# Neat Player Usage
python population_player_neat.py --resume-latest --generations 100
python train_neat.py --checkpoint neat-checkpoint-49 --generations 450

# Notes
---
20260821

Can start with just random search... reinitialize with random parameters over and over and keep the best ones.

First want to deploy the game as a more stable server... actually do I really care about this?

---
20260818

Updated neural player and hooked up to Grid World game. right now just does "random" moves based on random neural player inits, will need to implement some evolutionary search/training.

Created a random brain init, opted to use uuid strings for neuron ids (and use a neuron dictionary instead of a list)... will need to update this with the load from genome/df option I think. Also, need to build out encode and decode brain functions.

Had to rewire neuron output to use sigmoid (previously wasn't crunching with sigmoid and inputs were blowing). Rewired activation to more closely follow traditional network layer math ( sig( at-1 * decay + sum (wij * xi) + b) ). Also treated outputs as logits and was able to take a standard probability distribution using softmax to get direction from outputs.

Some ideas I had about where computing will head in the future:
- ids should be random (uuid)
- Adding new neurons should add connections to all existing neurons
- All neurons are connected to each other?
- Update method is done locally, i.e., pull all activations and update per existing activations (instead of propagating through each neuron). Idea is over time the state should settle.

Next need to implement a way to evolve the brain... can start with dumb evolutionary search + survival of the fittest.

---
20260812

Drafted an API for the first game, Grid World (will help when creating new players easily). Defines the I/O interface for playing the game and spectating. Noticing that my current API is not totally consistent. Sometimes the url is used and sometimes the json body is used for the same information. Need to update API to make this consistent.

Now, with the API, creating a new harness for my custom evolutionary player (starting in the jupyter notebook). Will either need to update the existing player client or make a new harness for this player. Then, need to write bootstrap for initial network structure.

---
20260806

Resuming work on implementing custom evolutionary algo.

---
20260721

Fixing bug where one of the players can't move.
Figured it out. It was potentially multiple players. The in bounds check didn't account for the wall padding that was added and the in bounds area at the ends would be considered out of bounds.

Eventually I want to make states for each class explicit. Not yet...

Nice, now need to handle game clean up? Maybe just run it with a ton of instances and see how big it gets.

Was able to add proper game ending and chatgpt implemented NEAT algo player based. Testing out to see if it is successul... will need to go back and understand the implementation better.

---
20260723

Stopping saving game history as this is creating a lot of data that i don't use. In the future need to find a more efficient way to save game history.
Thinking we need to push the compute on this...
restarting with ?

---
20260720

Resuming work on lobbies.

Splitting classes out into their own files to prep for server upgrades. Running a check on the gamer spectate and players again to see if that broke anything... mostly working, there seems to be a bug where one player will have 100 energy and never lose it, causing the game to never end. Not sure if that was already existing though...
![alt text](image.png)

Also spectator needs to be able to select different games.

Seems like there is a bug where the first player has no age and 100 energy. But is not order dependent, it's just some players get it.
Returning game state running so player is registered?
0 age means they are never updated by the game state. What is the init process?
There is a player alive filter on updates, are they dead somehow?
Get player interface doesn't check if they are dead or give feedback on that.
They are in fact making it into the game dead. They are added dead, init makes them alive, why are some being skipped? In the init function if player isn't placed then they will not be initialized (10 tries). Need to make this smarter. Keep a list of empty spaces (alteast for initialization) and randomly select from that list instead of randomly selecting. I think it might be getting worse because of the map borders adding a lot of spaces where the player can't spawn.

Ok that was the issue, fixed now.
Next goal is to detangle the world start/stop handling from the world engine...

Working through all the new lobby/engine related bugs with random players.
For some reason the player every goes up from 99 from 97
Seems timing based. After a certain number of ticks?
Alright, the issue was ? 

Everything seems to be working now after running the program again... also updated random player example to multithread span in a number of instances that end when the game is over.

Still need to handle databasing and lobby cleanup (right now game over lobbies aren't deleted).

Validating the spectator client really quick bc forgot.

BUG: last player seems to not move at all?

There is a race condition where the second player queued can get added to a new lobby before the first is created. I think this is probably fine/doesn't need to be fixed for now.

---
20260719

Training NN had some issues. Game ending/starting seemed to be bugged (sometimes giving 0 and then double reward on the next one)
Want to overhaul the game handling with lobbies.

---
20260623

Got NN hooked up to the game. Now need to implement the training for this.
Typically you run through a game and then train on the game history. I can try to set this up for one game...

Alright, i've implemented a basic training loop in neural_player.py
Not sure if the training actually works though... will let this run overnight to see.
Need to do a lot of game engine clean up and refactor to allow more seamless multiplayer.
Looking at the game logs there still seems to be some glitches. not sure if world engine side or training side.

Still an issue where some games will be 0 reward then next one double
```
Player Test, queued in world: 4e473410-b41f-42de-a896-815a246c155a
Episode 17, reward=0, epsilon=0.914
Player Test, queued in world: 4e473410-b41f-42de-a896-815a246c155a
Episode 18, reward=1085, epsilon=0.909
```

---
20260621

Trying to figure out how to implement a neat or traditional neural solver with this game. Need to think about how to handle the game ending and training loop.
Verified a neural model implementation, but with no training and game ending/starting handling (just hooked up a random init network and had it make moves in game).

Created PlayerClient to make hooking up models easier. Not sure if that is beneficial...
Need to figure out how to start games with not all players?

---
20260620

Adding some comments from ChatGPT on this repo

Main issues I’d fix first:

Immediate bug: get_player_interface() uses radius before defining it when game is not running, causing a crash.
Immediate bug: invalid move direction subtracts energy but then still uses int_direction, which may be undefined.
Lobby logic is hardcoded: num_players exists, but game starts only when len(self.players) > 9; this should be >= self.num_players.
No validation/security yet: any client can submit any world_id / player_id, so agents can move other players or crash with bad IDs.
Game loop backlog risk: the update loop drains the full action queue each tick, which can make the engine fall behind; your README already notes this symptom.
State and API are tightly coupled: world.py contains models, engine, lobby manager, API routes, and server startup. It will get hard to extend.

Suggested next refactor:

engine.py for World/Player, schemas.py for Pydantic models, server.py for FastAPI routes, clients/ for examples, and tests/ for movement, collision, energy pickup, lobby start, invalid IDs, and death/end conditions.

Best next feature: implement death + game end conditions, then lock down identity with a per-player token returned from /queue_game.

Working on death and end game conditions...

alright death handling and game end/restart have been handled.
I've also added game end handling including saving the history. Need to make an API to serve this history up.

Going to try and implement a basic AI player to play this game.

---
20260619

Still tring to setup the online portion of this...
have get player interface and handle move action...
need to somehow create a lobby for players...

request to join lobby.. give lobby id... waiting for players... when enough players start game and send game start message... then provide agent info... then allow moves


alright have made the following today:
- world engine
- lobbies for players to join
- http handlers for joining games and playing the sames
- spectator http handler

still need to implement death and end game conditions

did some perfomance testing and it seems that client side needs to use sessions otherwise it will get a connection refused error after some time.

will probably need to implement locked down interfaces to prevent misuse eventually, but for now we will assume everyone is a good actor

also need to save games and have a game history api.

game engine seems to fall behind action updates... (spectator will keep updating for a few seconds after the players stop giving updates).
