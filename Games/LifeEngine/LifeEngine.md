# Overview
Game inspired by [LifeEngine](https://github.com/MaxRobinsonTheGreat/LifeEngine/tree/master) created by EmergentGarden. LifeEngine simulates a basic world inhabited by simple organisms which can compete, survive, reproduce, and evolve. This implementation introduces neural brains and evolution of these brains to study the evolution of intellect/communication as well.


# World
 Worlds are simple - with energy and walls.

Food has the option of randomly spawning with each world tick. This parameter should be given a range from 0 (no food spawns) to 100% of every unoccupied cell (though setting to 100% would not be usefull).

Organisms cannot pass through or see through walls. Organisms should be able to fit through holes in walls if they are small enough (so some collision detection needs to be implemented).

There needs to be a renderer for these simulations, but they should also be able to run headless

User should be able to run a simulation by passing a config file and brain driver (would need to spawn instances of the brain driver for each new organism, not sure if this is the best approach or if we should try and isolate the process of world and brain driver a litte more) to a given simulation. Think the best approach is to expose some sort of API for an organism driver and then provide information the separate driver to operate a continually changing set of organisms.

# Organisms
Organisms are comprised of mouth, producer, mover, killer, armor, and eye building blocks (need to confirm we are going to use all those) which can evolve and grow increasingly complex over time. Additionally, organism control is exposed for to allow for custom implementation of logic/control; The intent being to connect organism control to neural networks and similar structures (also similarly allowed to evolve).

Will need to expose a harness for every organism from which the neural network/custom function can control.

There needs to be some additional, simple way for organism to communicatr. Maybe light cell, organism can control if it is on or off and others can see it.

Organism Rules
- Organism are comprised of cells which can be any number of: mouth, producer, mover, killer, armor, and eyes
- The max health of an organism is equal to its number of cells
- When an organism has eaten food equivalent to its number of cells it reproduces (spawns another organism)
- Organisms will die after living for X amount of ticks x its number of cells 
- Mouth - eats 1 or more food when adjacent to food block
- Producer - some percent change to generate food each tick
- Mover - allows organism to move 1 space or rotate once per tick
- Killer - does 1 damage to another organism in an adjacent cell per tick
- Armor - ignores effects of killer if adjacent
- Eyes - sees forwards X blocks
- Light cell - can be turned on or off by organism (other organism can see its status)

# Notes
For simplicity, might start with evolutions of static structures and only evolve the brain (neural network).
Evolution should follow standard models for genome encoding and mutation. Single organism reproduction should be used initially, but later multi-organism reproduction and genome cross over should be implmented.

Few long term ideas:
- Want to see how imbalance of functionality might force more complex interations between organisms
- Want to study the evolution of communication and language - need to implement functionality to facilitate that (i.e., way to communicate) and maybe distill features of the simulation result in emergence of communication/language

# Running the first experiment

From the repository root, with Python 3.10 or later:

```powershell
python -m Games.LifeEngine.runner Games/LifeEngine/example.json --driver forager
python -m Games.LifeEngine.runner Games/LifeEngine/example.json --driver neural --record run.jsonl
python -m Games.LifeEngine.runner Games/LifeEngine/example.json --driver random --render
```

The JSON map uses `#` for walls, `.` for open floor, `*` for food, and `O` for a founder's mover. Founders start with a mouth directly north of the mover and a north-facing eye one cell east. A turn rotates the footprint and sight direction 90 degrees around the mover. Each tick permits one cardinal translation, one turn, or waiting. A move or turn needs a free destination footprint at the beginning of the tick. Competing claims on the same destination cell cancel both moves.

Mouths collect cardinally adjacent food after movement. An organism can spend three food energy on one offspring per tick. Offspring start adjacent to the parent with the same orientation, and blocked births keep the stored energy. Age limits are calculated in ticks per body cell. Food spawn probability applies independently to each free floor cell at the end of each tick.

A custom driver subclasses `Driver` from `Games.LifeEngine.driver` and can be loaded with `--driver module:Class`. Implement `act(observations_by_id)` to return a mapping of organism IDs to `Action` values. The optional `on_birth` and `on_death` callbacks let you maintain per-organism controller state. The built-in neural driver inherits and mutates controller weights at birth.

The runner is headless by default. The optional Matplotlib window shows the same simulation. JSONL recordings contain configuration and driver metadata, followed by per-tick population, actions accepted for movement resolution, and birth and death records. Each birth contains the child's ID and its parent ID.
