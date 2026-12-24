# Ternary N-back

Use the same Python environment as the sparse driver (NumPy and Numba). Run from the repository root. Each experiment needs a fresh destination.

```powershell
python -m players.nback.runs.ternary_trial data/nback/example --config players/nback/runs/ternary_example.json --processes 3
python -m players.nback.runs.ternary_bench --widths 128 1152 --steps 1 3
```

The example lists every setting. The smaller ternary_pilot.json specifies the variants tested. Seeds share the game and mating streams. Each arm inherits defaults, including individual keys in dynamics, mutation and int8_mutation. Use a custom arm name with mode set to strict, accumulating or int8. Workers controls Numba threads per run. Processes controls concurrent runs. A positive hours value stops each run at the first generation boundary after its own time budget or at generations, whichever comes first. Set generations high for overnight tests. A zero hours value uses only generations.

## Connectivity

- Set fully_connected to true to fix every row at hidden incoming sources including itself. This overrides minimum, initial and maximum. Zero-weight edges remain legal and can reactivate. Add, remove and rewire operations have no available targets here.
- Set minimum to 1, initial to 16 and maximum to hidden to let initially sparse networks grow to full connectivity. Set initial and maximum to hidden with a smaller minimum to begin full and allow pruning. Supply actual integer counts in JSON.
- The pool reserves maximum slots per row. Increasing maximum increases memory for every player. Each slot uses a signed 16-bit source index and an 8-bit weight. There is no bit packing.

## Dynamics

The previous tick supplies all recurrent signals synchronously. Each symbol drives one binary input on every tick and a pulse on the first. Set pulse_gain to zero to disable the pulse. Equal min_steps and max_steps fix the update count. Strict neurons threshold the sum of weighted input, recurrent activity and bias. Accumulating neurons first move their previous potential toward zero by decay, add the sum, clip to the signed limit and threshold. Equality at either threshold fires. Signals are -1, 0 or 1. A threshold above the accumulator limit makes a neuron silent. Strict mode ignores decay and limit. Hidden state resets for each stream. Each dense output row receives the last tick and predicts one for a positive sum including bias.

Founder zero probabilities specify each weight family separately. positive_probability is conditional on a nonzero weight and controls activation of dormant connections. A weight edit changes a nonzero to zero or a zero to a signed unit. Bias, threshold and decay edits use edit_size and clip at configured limits. Output edits sample all rows and columns uniformly, including the separate integer bias column. Each hidden mutation count is Poisson with mean base times (hidden / reference_size) raised to exponent. Output has an independent unscaled mean. The probability of a step_size tick change is independent. Crossover copies whole incoming rows and output rows independently with mate_probability conditional on crossover. Survivors retain their original genomes.

## Measurements

The runner saves resolved settings, leader history, NPZ checkpoints, delay scores and summaries. Load a checkpoint with numpy.load and construct Genome from its named fields in Genome._fields order. Pass its steps, binary stream and Dynamics to replay for predictions and every tick. The trial uses the standard fused score at 95% mastery and explicit prediction scoring for custom cutoffs. Depth starts at delay one and stops at the first failure. Decoded depth uses a ridge regression after a shared depth-symbol warm-up and separate fit/test streams. Active fraction measures nonzero end-of-symbol states. Dormant counts neurons never active after warm-up. Period zero and period one refer to constant input symbols. A value of 1 indicates a stationary transmitted pattern, larger values indicate the shortest repeating suffix over three cycles, and 0 means no detected period. This does not prove the accumulator has entered a permanent cycle.
