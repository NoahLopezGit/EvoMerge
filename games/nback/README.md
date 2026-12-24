# N-back delayed copy

Predict the symbol received N game steps ago. Each run uses one fixed delay. For example, with delay 2 and stream A B B A A, the scored targets are A B B at positions 3 through 5. Every player receives the same new random stream each generation. State starts at zero and the first N predictions receive no score. Accuracy is correct predictions divided by length minus N. Chance accuracy for the binary game is 50%.

The game calls predict(players, stream) once per generation. Drivers return one row per player in the supplied order and one prediction per symbol. Predictions must be causal. The reference driver reads the current symbol only, with no target feedback. Parents survive under their original IDs. Ties favor earlier births. Vacancies go to children of the survivors in rank order, round-robin.

## Thinking driver

Each hidden unit uses the sequence-memory driver's leaky tanh and fan-in scaling. Each player inherits a single integer budget, initially uniform from 1 through 8. It counts all network updates per symbol, including the input tick. With probability 0.05 per birth the budget changes by +1 or -1 with equal probability, clamped at the configured limits. The symbol remains visible, with a separate pulse on the first tick only. The largest final output logit selects the answer, with the first index winning ties. Internal ticks incur no fitness penalty.

## Running

From the repository root, choose a fresh output directory.

    python -m players.nback --delay 3 --seed 42 --output data/nback/example
    python -m players.nback --help

Set --min-steps and --max-steps to the same value for fixed computation. Defaults use 128 hidden neurons, 100 players, 20 parents, 100 generations, 100 symbols per stream, 0.001 mutation probability and 0.3 Gaussian scale. Seeds generate separate network, training and test random streams.

Each run writes config.json, scores.csv (rank, player ID, accuracy and budget per generation), and leader.json (final training leader, weights, rates, budget and independent test scores). Held-out scores do not influence evolution. Run python -m players.nback.runs.baseline --output data/nback/replication to repeat the small-network sweep.

## Simultaneous depth experiment

Run from the repository root with NumPy, Numba and Matplotlib installed. Use a fresh directory and pass the same path to both commands.

    python -m players.nback.runs.train_depth --output data/nback/depth32
    python -m players.nback.analysis.validate_depth --root data/nback/depth32

This mode uses the same binary input and new-symbol pulse, with 32 independent output logits. Logit k predicts the symbol k positions before the current one. Positive means B, otherwise A. After k warm-up symbols that output contributes 256 - k predictions. Each new stream resets the network. All outputs share the same hidden state and budget. There are no level-specific inputs or extra forward passes for a new level.

Fitness sorts by the number of consecutive outputs clearing 95% from depth one, then accuracy on the first failed output, then mean accuracy across all outputs. Exact ties favor older players. The game keeps scoring deeper outputs after a miss. A player passing all 32 has a mastered count of 32 and a frontier value of 1.

Each seed directory contains the training configuration, all ranks, and leader snapshots at generation 1, every 50 generations and the final generation. A snapshot stores hidden and output matrices including biases, update rates, the thinking budget and player ID. Validation uses 32 shared unseen streams. The final test uses 100 separate streams. Neither influences training.

## Two-parent reproduction

The simultaneous game accepts --crossover-rate between 0 and 1. Zero (the default) preserves the earlier one-parent behavior. For example, run the following from the project root using a fresh output path.

    python -m players.nback.runs.train_depth --crossover-rate 0.5 --output data/nback/depth32_cross50

The original ranking, parent survival and round-robin assignment of first parents still apply. For each crossed birth the second parent is chosen uniformly from the remaining survivors. Each hidden row, including the bias and the matching update rate, comes from either parent with equal probability. Each output row and the update budget get independent draws. Recurrent columns retain their index, so an incoming row can depend on neurons inherited from the other parent. The algorithm assumes compatible neuron indices. It does not align functionally similar units before crossing them.

The usual weight, rate and budget mutations run after recombination. Mating and row choices use independent random streams. When crossover is enabled the scores CSV includes parent and mate IDs. Founders have neither. Surviving players retain their original ancestry.

### Replicate the matched comparison

The comparison uses three seeds and 5,000 generations, with baseline data under data/nback/depth32. Use a fresh training directory for new runs. The NBACK_ANALYSIS_ROOT environment variable selects which run the diagnostic, activity and structure scripts read and write. In PowerShell, after training, run the following in a new shell.

    $env:NBACK_ANALYSIS_ROOT = "data/nback/depth32_cross50"
    $env:OPENBLAS_NUM_THREADS = "1"
    python -m players.nback.analysis.validate_depth --root $env:NBACK_ANALYSIS_ROOT
    python -m players.nback.analysis.probe_depth
    python -m players.nback.analysis.plot_depth
    python -m players.nback.analysis.activity
    python -m players.nback.analysis.structure
    python -m players.nback.analysis.structure_summary
    python -m players.nback.analysis.plot_structure
    python -m players.nback.analysis.compare_crossover

The last command compares the two named directories. Each experiment contributes one validation observation every 50 generations, excluding generation 1 from the averages. For selection rates, a newborn is counted once, according to whether it ranks in the top 20 in its birth generation.
