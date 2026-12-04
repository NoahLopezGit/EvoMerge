# Life Engine

Life Engine is a grid simulation for experimenting with the evolution of organism controllers. Organisms forage, reproduce, and die of old age. They share a fixed body with a mouth, a mover, and an eye. With the neural driver, offspring inherit controller weights with random mutations.

## Run a simulation

Use Python 3.10 or later. From the EvoMerge repository root, run the sample world headless:

```powershell
python -m Games.LifeEngine.runner Games/LifeEngine/example.json
```

The runner prints the final tick, population, and total offspring. Choose another controller or save a run with:

```powershell
python -m Games.LifeEngine.runner Games/LifeEngine/example.json --driver neural --record run.jsonl
```

For the optional visual view, install NumPy and Matplotlib and pass `--render`:

```powershell
python -m pip install numpy matplotlib
python -m Games.LifeEngine.runner Games/LifeEngine/example.json --driver random --render
```

Use `--render-window X Y` to draw the first X ticks of each Y-tick interval. For example, this draws ticks 1–10, 101–110, 201–210, and so on. The simulation and any recording still include every tick.

```powershell
python -m Games.LifeEngine.runner Games/LifeEngine/example.json --render-window 10 100
```

Use integers with `1 <= X <= Y`. Choose either `--render-window` or `--render`.

| Driver | Behavior |
| --- | --- |
| `forager` (default) | Waits to eat adjacent food, moves forward toward visible food when possible, and otherwise explores. |
| `random` | Picks randomly among legal actions, including waiting. |
| `neural` | Scores legal actions with a single-layer neural controller. Founders get random weights, and offspring get mutated copies of their parent's weights. |

## Configure a world

Copy [example.json](example.json) and edit its settings. The map must be a nonempty rectangle. Use `.` for open floor, `#` for a wall, `*` for initial food, and `O` for a founder's mover. Leave room for each founder's mouth one cell north and eye one cell east. The eye initially looks north.

| Field | Default | Meaning |
| --- | --- | --- |
| `map` | Required | Array of equal-length map rows. |
| `seed` | `0` | Random seed for the world and built-in drivers. |
| `ticks` | `300` | Number of ticks to run. |
| `food_spawn_probability` | `0.025` | Chance from 0 to 1 that each empty floor cell gains food at the end of a tick. |
| `lifetime_per_cell` | `100` | Ticks of life per body cell. |
| `vision_range` | `5` | Maximum length of the eye's forward ray in cells. |
| `mutation_sigma` | `0.15` | Standard deviation of the neural weight mutation. Set to 0 for exact inheritance. |
| `hard_population_limit` | `null` | Maximum living population, including founders. |
| `soft_population_limit` | `null` | Population above which ambient food spawning slows. Must be below the hard limit when both are set. |
| `upkeep_energy_per_tick` | `0` | Whole units of energy each organism spends per tick. Set to 0 to disable upkeep and starvation. |
| `food_energy` | `1` | Whole units of energy gained per food tile eaten. |
| `starting_energy` | `0` | Whole units of energy assigned to each founder and newborn. |
| `reproduction_energy_multiplier` | `1` | Energy cost per body cell. The total is rounded up to a whole unit. |

### Control population

Add these fields at the top level of your config to enable all three controls:

```json
{
  "hard_population_limit": 100,
  "soft_population_limit": 70,
  "upkeep_energy_per_tick": 1
}
```

The hard limit applies after deaths, and each birth immediately fills a slot. If eligible parents outnumber free slots, the engine uses a seeded shuffle. Parents skipped at the cap keep their energy. A config with more founders than the hard limit is rejected.

With a soft limit, food spawns at the base probability through that population. Above it, the probability falls linearly to zero at the hard limit. With only a soft limit, the engine multiplies the base probability by the soft limit divided by the current population once the threshold is passed. The calculation uses the population after births and deaths and leaves existing food in place.

Organisms pay upkeep after feeding and before reproduction. If they cannot pay in full, they spend their remaining energy and lose one health. Paying in full restores one health up to the three-cell maximum. An organism starves at zero health. Newborns begin paying upkeep on their first active tick.

### Generate a random map

Replace `map` with `map_generation` in the JSON config:

```json
{
  "seed": 42,
  "map_generation": {
    "width": 40,
    "length": 25,
    "founder_count": 10,
    "wall_probability": 0.05,
    "initial_food_probability": 0.1,
    "border_walls": true
  }
}
```

`width` is the number of columns and `length` is the number of rows. Both include the one-cell border when enabled. The remaining settings are optional and default to two founders, the probabilities shown above, and an enabled border. The generator reserves nonoverlapping founder footprints first, then samples walls and initial food on the remaining cells. If founder placement fails on a crowded map, increase the dimensions or lower the founder count. Initial food density is separate from food spawning during the run.

The same settings and top-level seed generate the same map. Run the generated config with the same CLI command as a hand-written config. The JSONL header stores the generated map as ASCII rows.

## Simulation rules

Each organism can move one cell north, east, south, or west, turn 90° around its mover, or wait. Turns rotate the body and the eye's sight direction together. The full destination footprint must fit against the terrain and occupancy at the start of the tick. If two actions claim the same destination cell, both are canceled. Walls and bodies stop the eye's view.

After movement, mouths collect food from cardinally adjacent cells. Organisms reaching their age limit die before reproduction. A surviving organism can produce one offspring in an adjacent footprint by paying the body cell count times `reproduction_energy_multiplier`, rounded up. If placement is blocked, the parent keeps its energy. Newborns receive their configured starting energy and first act on the following tick.

## Write a custom driver

Save this example as `my_driver.py` in the repository root:

```python
from Games.LifeEngine.driver import Action, Driver


class TurnDriver(Driver):
    def act(self, observations_by_id):
        return {
            organism_id: Action.RIGHT if Action.RIGHT in obs.legal_actions else Action.WAIT
            for organism_id, obs in observations_by_id.items()
        }
```

```powershell
python -m Games.LifeEngine.runner Games/LifeEngine/example.json --driver my_driver:TurnDriver
```

The runner creates one driver per simulation. Each call to `act` receives all living organisms' observations from the same pre-movement state. Observations contain age, energy, orientation, mouth neighbors, forward sight, and legal actions before competing claims are resolved. Missing or invalid actions default to waiting. Override `on_birth(organism_id, parent_id)` and `on_death(organism_id)` to manage controller state by organism ID. Founders receive `parent_id=None`.

## Read run records

`--record` creates a new JSON Lines file. The first line contains the config and driver metadata. Tick 0 records the founders. Later lines contain the population, births with parent IDs, deaths, and actions admitted to movement resolution. An admitted action can still be canceled by a competing claim. The log also includes starvation death IDs, the number of eligible parents skipped at the cap, and the effective food spawn probability.

See [LifeEngine.md](LifeEngine.md) for the design notes and future experiments.
