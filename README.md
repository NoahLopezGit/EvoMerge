# Overview
EvoMerge is collection of an games/evolutionary player algotrithms with the goal of observing the evolution of intelligence. The concepts backing these implementations are based on the idea that intelligence can emerge given evolutionary algorithms in the right environment. These game environments shall be carefully tailored to distill out the conditions for said general intelligence:
- Competition - allows increasing complexity without manually crafting increasing levels of complexity
- Communication - basis for formation of more complex, multi AI systems
- Emergent Environmental Complexity - the environment should be able to scale in complexity as the AIs do (think in minecraft when you put blocks together to build things and then build things with those things)

# Games
## Grid World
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
