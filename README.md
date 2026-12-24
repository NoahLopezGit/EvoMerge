# EvoMerge

## Overview

EvoMerge is a collection of games, neural network players, and experiments that explore how evolution can produce intelligent behavior. The games test different abilities, from surviving in a shared world with limited resources to remembering a sequence and predicting past inputs as new ones arrive.

During training, a population of players competes for scores. The strongest performers pass their traits to the next generation through mutation and, in some experiments, crossover. By changing network size, connectivity, and the number of computation steps per input, the experiments investigate what helps memory evolve and where progress stalls.

The repository includes the game rules, training scripts, and analysis tools, along with reports comparing training performance with results on unfamiliar sequences. Start with the [games](#games), browse the [reports and summaries](#reports-and-summaries), or [set up a training machine](#set-up-a-training-machine) to run an experiment.

## Games

| Game | What the player does | Further reading |
| --- | --- | --- |
| **Grid World** | Navigate around walls and collect energy to stay alive. Movement costs energy, and energy drains even while standing still. | [Rules](games/grid_world/grid_world_rules.md) / [Development notes](games/grid_world/daily_notes.md) |
| **Sequence Memory** | Watch a sequence of indicators, then reproduce it in order. Each new level adds one item to remember. | [Trial and scoring rules](games/sequence_memory/sequence_memory_description.md) / [Testing report](players/sequence_memory/testing_report.md) |
| **N-back** | Predict the symbol seen N steps ago while new symbols keep arriving. The depth experiment asks one network to predict several delays at once. | [Game and experiments](games/nback/README.md) / [Ternary models](players/nback/ternary.md) |

### Grid World roadmap

![game photo](game_photo.png)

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

## Reports and summaries

- **Sequence Memory**. The [testing report](players/sequence_memory/testing_report.md) compares training scores with exhaustive recall tests. The best players in both 1,000-generation runs reached level 5 but failed all five trials at that level.
- **N-back**. Follow the experiments from [network structure and crossover](daily_notes/2026-12-13.md) through [network size and eight-bit arithmetic](daily_notes/2026-12-14.md), [sparse connectivity](daily_notes/2026-12-16.md) and the [ternary pilot](daily_notes/2026-12-21.md). In the subsequent eight-hour strict ternary run, all three evolved leaders passed delays 1 through 6 on two independent tests. Only a separate supervised adjustment to the output weights brought them to seven.

### Local experiment files

Git ignores `data/`. These paths are available on machines with the corresponding experiment outputs.

| Experiment | Where to look |
| --- | --- |
| N-back baseline | `data/nback/baseline/summary.csv` |
| Simultaneous N-back | `data/nback/depth32/report.md` and `data/nback/depth32/structure/report.md` |
| Eight-hour strict ternary run | `data/nback/ternary_strict_h1152_k16_8h/results/` contains `report.md`, `summary.csv` and `overview.png` |
| Life Engine population studies | Under `data/LifeEngine_testing/`, see the README and CSV summaries in `hyperparam_testing/`, `hyperparam_testing_food_high/` and `hyperparam_testing_increased_map/` for how food availability and map size affected survival and reproduction. |

## Set up a training machine

Use 64-bit Python 3.13 on a workstation or a remote CPU host. Check out the repository and run all commands from its root. N-back and Sequence Memory run locally without a game server or GPU.

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Linux or macOS**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Activate the same environment in each new terminal. Run `python -m pip check` to check installed dependencies and `python -m unittest discover -s tests` to run the tests. The separate Gridworld neural player also needs `python -m pip install torch`.

## Train a player

Under each player, `drivers/` contains model implementations, `runs/` contains trainers and experiments, and `analysis/` contains evaluation and plotting tools where available. Use `python -m` from the repository root so package imports resolve.

### N-back quick start

Run two generations with a small population to check the installation.

```sh
python -m players.nback --output data/nback/smoke --delay 3 --seed 42 --generations 2 --population 10 --parents 2 --hidden 32 --test-streams 4
```

The final JSON reports training and held-out accuracy. The output directory contains `config.json`, per-generation rankings in `scores.csv`, and the winning model in `leader.json`. Choose a **fresh output directory** for each N-back experiment. Git ignores `data/`, so copy results off temporary hosts before shutting them down.

For a longer run, use the default population and increase the generation count.

```sh
python -m players.nback --output data/nback/delay3-seed42 --delay 3 --seed 42 --generations 500
python -m players.nback --help
```

See the [N-back guide](games/nback/README.md) for depth training, validation and plots.

### Ternary N-back experiments

The [example configuration](players/nback/runs/ternary_example.json) compares strict, accumulating and int8 models across three seeds. Numba compiles kernels on first use, so the first generation can take longer.

```sh
python -m players.nback.runs.ternary_trial data/nback/ternary-example --config players/nback/runs/ternary_example.json --processes 1
```

For an overnight experiment, copy the JSON, edit the copy and pass its path to `--config`. Set `defaults.hours` to 8 and raise `defaults.generations` enough to avoid stopping early. The time limit applies **per seed and arm** and is checked at generation boundaries. With one process the nine runs execute sequentially. Increase `--processes` for concurrent runs and budget `defaults.workers` CPU threads per process.

Check each run's `leaders.csv` for progress and `leader_*.npz` for checkpoints. The experiment root contains `plan.json` and `summary.csv`. See the [ternary guide](players/nback/ternary.md) for connectivity and mutation settings.

### Sequence Memory

```sh
python -m players.sequence_memory --generations 10 --seed 42
python -m players.sequence_memory --help
```

The trainer prints the best level and trial passes each generation. See the [game description](games/sequence_memory/sequence_memory_description.md) for selection and mutation settings.

### Gridworld NEAT

Start the server in one terminal. It binds to all interfaces on port 8000. Keep the port private and run the trainer on the same host.

```sh
python -m games.grid_world.server
```

In a second terminal with the environment activated, run a short training session.

```sh
python -m players.gridworld_players.runs.population_player_neat --generations 2
```

The trainer reads [neat_config.ini](players/gridworld_players/runs/neat_config.ini) and writes `winner_genome.pkl` in the working directory. Save it before starting another run. To resume from a saved checkpoint, pass `--checkpoint` followed by the path to a trusted `neat-checkpoint-*` file.
