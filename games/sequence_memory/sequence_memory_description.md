# Sequence memory

Players observe a randomly generated sequence of indicators, then reproduce it in order. Level 1 has sequences of length 1, level 2 length 2, and so on. Indicators are sampled independently, so consecutive items may be identical.

## Trial

Each observation consists of one binary value per indicator followed by a binary phase value: 0 means observe and 1 means respond. During observation, each item is shown as a one-hot frame followed by an all-zero indicator frame. Actions in this phase are ignored. During response, indicators remain zero and the phase value is 1.

A response selection starts with a one-hot output and is committed by a subsequent all-zero output. Holding the same one-hot output does not create additional selections. While a selection is pending, other nonzero frames are ignored; malformed frames (including multi-hot outputs) are also ignored and do not cancel the selection. A zero frame with no pending selection does nothing. Each committed selection is checked immediately: an incorrect selection fails the trial, and committing the final correct selection ends it successfully.

The response phase lasts at most `timeout_factor * sequence_length` ticks, including the final zero frame. The integer timeout factor must be at least 2. If the final selection has not been committed by the last tick, the trial fails. Every trial resets the player's memory.

## Levels and generations

Each player begins at level 1 and plays exactly Y trials at each level. X or more passes advances the player to the next level; otherwise the player finishes. Fitness is based on pass/fail outcomes: rank players by highest level reached, then by number of passes at that level. Ties are broken by birth order. No partial-sequence credit is awarded.

The highest-ranked parents survive with their existing IDs and weights. The runner retires everyone else and fills the vacancies with offspring, cycling through the parents in rank order. With the defaults, 4 parents survive and produce 16 offspring. If everyone survives, no offspring are born. Each generation evaluates all players from level 1. After the final generation, the runner cleans up all remaining players.

## Driver contract

The game assigns unique player IDs and calls:

- `on_birth(player_id, parent_id, *, mutate=True)` creates a random initial player when the parent is `None`. Otherwise the runner requests a child with normal mutation. Surviving parents receive no new birth call.
- `on_trial_start(player_id)`: reset the player's transient memory before each trial.
- `act(player_id, observation)`: return a vector of exactly one integer 0 or 1 per indicator. Other types, lengths or values are invalid frames and ignored. Observations are binary indicator values followed by the phase value.
- `on_death(player_id, player_performance)`: clean up a player after its genome is no longer needed. Performance contains the highest level, its pass/fail counts and total trial counts.

The runner orders calls for each player. Drivers must support calls for different players concurrently. The included runner currently evaluates players sequentially, while the included driver protects its shared state for concurrent use. Driver exceptions propagate to the caller.

## Running

From the repository root, run `python -m players.sequence_memory --generations 10 --seed 42`. Use `--help` for population, indicator, trial, selection and mutation settings. The seed makes sequence generation and the included driver's evolution reproducible. This reference driver is a small recurrent binary neural network, intended as a starting point for experiments rather than a guarantee of learning.

The reference network batches independent trials within a level using NumPy. Each trial starts with zeroed memory. The network skips unused outputs during presentation and ignores responses after a trial ends. Drivers without batch support and subclasses of the reference driver use the sequential path by default.

Use `--output data/sequence_memory/example` to create a new results directory. It contains the settings and seed in `config.json`, one row per player per generation in `scores.csv`, and the first network to achieve the best observed (level, passes) in `best.json`. Supply the recorded seed with `--seed` to reproduce the run.

For large networks, `--vectorized` samples initial genomes and mutations with NumPy. This preserves independent per-weight mutation and the Gaussian adjustment distribution. The random stream differs from the default Python generator, so use the same mode and seed when repeating an experiment.

Each hidden neuron inherits its own update rate a, initialized uniformly in [0, 1]. On every frame, including blanks, its state becomes (1 - a) times the old state plus a times the tanh candidate. Rates mutate independently using the same probability and Gaussian scale as weights, then clamp to [0, 1]. Initial weights and biases are uniform within ±sqrt(3 / fan_in), where fan_in excludes the bias and includes recurrent inputs for hidden neurons. Best-network snapshots include the update_rates array in hidden-row order. For old experiments, RecurrentDriver(legacy=True) restores unit rates and the original ±1 initialization.
