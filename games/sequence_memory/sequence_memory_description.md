# Sequence memory

Players observe a randomly generated sequence of indicators, then reproduce it in order. Level 1 has sequences of length 1, level 2 length 2, and so on. Indicators are sampled independently, so consecutive items may be identical.

## Trial

Each observation consists of one binary value per indicator followed by a binary phase value: 0 means observe and 1 means respond. During observation, each item is shown as a one-hot frame followed by an all-zero indicator frame. Actions in this phase are ignored. During response, indicators remain zero and the phase value is 1.

A response selection starts with a one-hot output and is committed by a subsequent all-zero output. Holding the same one-hot output does not create additional selections. While a selection is pending, other nonzero frames are ignored; malformed frames (including multi-hot outputs) are also ignored and do not cancel the selection. A zero frame with no pending selection does nothing. Each committed selection is checked immediately: an incorrect selection fails the trial, and committing the final correct selection ends it successfully.

The response phase lasts at most `timeout_factor * sequence_length` ticks, including the final zero frame. The integer timeout factor must be at least 2. If the final selection has not been committed by the last tick, the trial fails. Every trial resets the player's memory.

## Levels and generations

Each player begins at level 1 and plays exactly Y trials at each level. X or more passes advances the player to the next level; otherwise the player finishes. Fitness is based on pass/fail outcomes: rank players by highest level reached, then by number of passes at that level. Ties are broken by birth order. No partial-sequence credit is awarded.

A generation contains a configured population of players. Once all have finished, the runner selects the highest-ranked parents and creates the next generation. Offspring start at level 1. Reproduction happens before the old players are cleaned up, so the driver can retain their genomes until then. Initial players have no parent. A generation limit controls how long a run lasts; after the last generation, players are cleaned up without reproduction.

## Driver contract

The game assigns unique player IDs and calls:

- `on_birth(player_id, parent_id)`: create a new player, randomly if the parent is `None`, or from the specified parent otherwise. The driver owns genomes and mutation.
- `on_trial_start(player_id)`: reset the player's transient memory before each trial.
- `act(player_id, observation)`: return a vector of exactly one integer 0 or 1 per indicator. Other types, lengths or values are invalid frames and ignored. Observations are binary indicator values followed by the phase value.
- `on_death(player_id, player_performance)`: clean up a player after its genome is no longer needed. Performance contains the highest level, its pass/fail counts and total trial counts.

The runner orders calls for each player. Drivers must support calls for different players concurrently. The included runner currently evaluates players sequentially, while the included driver protects its shared state for concurrent use. Driver exceptions propagate to the caller.

## Running

From the repository root, run `python -m players.sequence_memory --generations 10 --seed 42`. Use `--help` for population, indicator, trial, selection and mutation settings. The seed makes sequence generation and the included driver's evolution reproducible. This reference driver is a small recurrent binary neural network, intended as a starting point for experiments rather than a guarantee of learning.
