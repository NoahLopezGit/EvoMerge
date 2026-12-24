# EvoMerge memory experiments · December 22, 2026

**The strongest early learner changed with the number of thinking steps.** At one tick, sparse strict ternary passed two delays in four of five populations. At four ticks, dense INT8 passed two in all five. Dense Float64 exposed the most information to a fitted decoder under either timing policy. The deepest independently reproduced evolved result remains eight consecutive delays in the 128-neuron Float64 overnight run.

This review covers the saved sequence_memory and N-back experiments through December 22. Three new tests answer different questions. We replayed the sequence champions exhaustively, evolved 110 fresh N-back populations under matching conditions, and replayed all 18 overnight final leaders on the same unseen sequences. See [individual matched results](comparison.csv), [summary](means.csv), [overnight replay](historical.csv) and [speed trials](speed.csv).

![Matched accuracy, accessible memory and processing speed](overview.png)

## 1. Direct comparison across architectures

Each entry below averages five final leaders. The test used **128 hidden neurons, 25 players, five surviving parents, 200 generations, 50% crossover, 32 simultaneous binary outputs and 256 symbols per stream**. Each architecture ran at one and four fixed ticks. The 110 populations used 550,000 training evaluations. New seeds 7101–7105 shared game streams and mating draws across configurations. Within a seed, ranking determines actual parents. The drivers retain their own initialization, mutation rules and random draws.

Depth is the longest prefix of delays each meeting 95% mean accuracy on 128 identical unseen streams. A network can predict a later delay well and still score low if an earlier delay fails. The second column pair reports mean 2-back accuracy regardless of 1-back. Probe depth fits linear outputs to frozen hidden states using 32 separate streams, excluding the first 32 symbols and using ridge penalty 0.001 with an unpenalized intercept. Evolved scores count all valid positions per delay. Probes use normalized INT8 hidden values and the transmitted states from the ternary networks. No probe informed training.

**In every cell, the left number is one tick and the right number is four ticks.**

| Architecture or variant | Mean depth | 2-back accuracy % | Probe depth | ms per generation |
|---|---:|---:|---:|---:|
| Dense Float64 | 1.2 / 1.8 | 67.4 / 96.3 | 6.4 / 6.4 | 9.79 / 25.65 |
| Dense INT8, AVX-VNNI | 1.0 / 2.0 | 82.2 / 97.7 | 5.6 / 5.4 | 1.80 / 4.69 |
| Sparse INT8 | 1.4 / 1.0 | 69.1 / 72.3 | 5.0 / 3.6 | 5.59 / 15.87 |
| Sparse strict ternary | 1.8 / 1.0 | 95.9 / 70.9 | 3.0 / 1.2 | 6.41 / 15.75 |
| Sparse accumulating ternary | 1.0 / 0.8 | 62.9 / 59.9 | 1.0 / 1.2 | 6.77 / 16.74 |
| Fully connected strict ternary | 0.2 / 1.0 | 56.1 / 65.3 | 2.0 / 1.0 | 23.51 / 82.40 |
| Fully connected accumulating ternary | 0.0 / 0.0 | 48.7 / 48.1 | 0.2 / 0.0 | 23.27 / 83.96 |
| Short accumulator | 1.6 / 1.0 | 88.0 / 87.4 | 2.8 / 1.6 | 6.97 / 17.82 |
| Sparse INT8, doubled counts | 1.2 / 0.6 | 66.2 / 59.9 | 4.6 / 3.2 | 5.46 / 16.22 |
| Dense INT8, adaptive count | 1.0 / 1.4 | 85.4 / 86.6 | 5.0 / 5.0 | 2.29 / 5.14 |
| Dense INT8, split adaptive counts and scales | 1.0 / 1.4 | 79.1 / 80.6 | 4.8 / 4.2 | 2.34 / 5.51 |

Sparse runs start at 16 inputs per neuron and allow 1–128. Fully connected runs fix all 128 sources, including self, with zero weights allowed. Short accumulation changes the potential limit from 31 to 7 and starting decay from 1–4 to 3–6 together. Both INT8 adaptation variants change reproduction parameters within the same dense numerical architecture. Portable and AVX-VNNI dense INT8 implement the same arithmetic. The original two-logit single-delay driver uses the floating recurrence and a different game, which is assessed separately below.

### Which results were consistent?

- At four ticks, dense INT8's 2-back ranged from 96.8% to 99.0%. Float64 passed two in four seeds. At one tick, sparse strict ternary ranged from 94.6% to 97.2%. It beat its four-tick counterpart in all five seeds. Dense INT8 favored four ticks in all five.
- Thresholds matter. One-tick sparse INT8 reached 97% or better at 2-back twice but hovered around 50% three times. A mean of 69% describes no individual well. The [means file](means.csv) lists depth by seed. All 32 per-delay accuracy estimates and approximate 95% margins across test streams are in comparison.csv. Those margins do not capture variation across evolutionary seeds.
- No fresh final leader passed three. This is an early-learning comparison. Do not extrapolate a ceiling from 200 generations.
- The CPU speed lead belongs to optimized dense INT8 here. The current sparse and ternary drivers have indexed reads and the ternary driver stores each weight in a byte. At 128 neurons and four ticks, AVX-VNNI took 4.69 ms per generation versus 11.36 ms for portable dense INT8 and 25.65 ms for Float64. The result includes implementation differences such as compiled scoring and reproduction. It does not measure intrinsic numerical precision in isolation.

### Equal recurrent updates

Four updates per symbol buy more computation. We replayed the [generation-50 four-tick checkpoints](updates.csv) against the generation-200 one-tick checkpoints. Both budgets involve 1.28 million whole-network recurrent updates per seed. They differ in generations, training examples, readouts and selection opportunities. This is not a wall-time match.

| Architecture | 1 tick × 200 generations, mean depth | 4 ticks × 50 generations | Average accuracy on delays 1–3, same order |
|---|---:|---:|---:|
| Dense Float64 | 1.2 | 1.0 | 73.0% / 74.3% |
| Dense INT8 | 1.0 | 1.0 | 77.0% / 76.8% |
| Sparse INT8 | 1.4 | 0.6 | 72.7% / 69.0% |
| Sparse strict ternary | 1.8 | 0.6 | 88.4% / 66.3% |
| Sparse accumulating ternary | 1.0 | 0.0 | 70.2% / 60.7% |
| Short accumulator | 1.6 | 0.6 | 83.9% / 69.7% |

The four-tick dense INT8 advantage disappears on these equal-update measures. The strict ternary advantage at one tick is substantial on both comparisons. One tick also reduces dependency latency for hardware inference.

## 2. Long-run comparison on identical unseen streams

We tested the final saved leader for every overnight seed using exactly the same suite as the new trials. These groups shared roughly eight hours of training per seed, with differing widths, timing, software and mutation policies. Treat this as a comparison of finished systems. Only the fresh trials control width and number of generations.

| Experiment | Final depths, seeds 41 / 42 / 43 | Mean | Linear depths | Mean accuracy, delays 1–8 |
|---|---|---:|---|---:|
| [Float64 128](../depth32_cross50_8h/results/report.md) | 8 / 6 / 6 | 6.67 | 9 / 7 / 7 | 94.73% |
| [Float64 256, four ticks](../depth32_h256_fixed4_8h/results/report.md) | 3 / 3 / 3 | 3.00 | 9 / 8 / 9 | 71.53% |
| [Dense INT8 1,024, four ticks](../depth32_h1024_vnni_fixed4_8h/results/report.md) | 1 / 1 / 1 | 1.00 | 5 / 5 / 4 | 56.49% |
| [Sparse INT8 1,152](../sparse_h1152_k16_8h/results/report.md) | 4 / 6 / 1 | 3.67 | 7 / 10 / 5 | 81.68% |
| [Sparse INT8 1,152, doubled](../sparse_h1152_k16_budget2x_8h/results/report.md) | 4 / 5 / 6 | 5.00 | 6 / 8 / 11 | 82.46% |
| [Strict ternary 1,152](../ternary_strict_h1152_k16_8h/results/report.md) | 6 / 6 / 6 | 6.00 | 7 / 8 / 7 | 87.20% |

The strongest evolved model is [Float64 seed 41](../depth32_cross50_8h/results/41/leader_39744.npz). The best linear result is the [one-tick sparse INT8 seed 43](../sparse_h1152_k16_budget2x_8h/results/43/leader_33143.npz). The best strict ternary finalist by next-delay accuracy is [seed 42](../ternary_strict_h1152_k16_8h/results/strict_42/leader_020147.npz), reaching 82.20% on 7-back.

Close calls explain some differences from prior reports. Float64 seeds 42 and 43 scored 94.77% and 94.97% on 7-back. The earlier 1,000-stream test placed seed 42 just over 95% using batched NumPy and just under using the compiled kernel. This comparison uses compiled scoring and checked that the recorded Float64 traces reproduce the same answers. Eight consecutive delays have independent confirmation. A training depth of ten did not survive held-out validation.

## 3. What the original sequence_memory tests established

The [original game](../../../games/sequence_memory/sequence_memory_description.md) asks for exact ordered reproduction. Each symbol is separated by a blank. During response, a one-hot choice has to be committed with a zero frame before timeout. A trial receives no credit for a correct prefix. The logged level is where play stopped. The first experiments used three successes in five trials for advancement. The leaky run used six in ten. The short training test at each level makes lucky advances possible.

We [replayed every binary string](sequence.csv) of lengths 1–10 against each saved best genome, 2,046 strings per model. The counts below are exact successes over all possible strings of each length.

| Saved champion | Logged generations | Highest level reached | Length 2 | Length 3 | Length 4 | Length 5 | Length 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [8 neurons, 20 players](../../sequence_memory/run_10000/config.json) | 4,289 | 6 | 3/4 | 4/8 | 6/16 | 4/32 | 3/64 |
| [128 neurons, 100 players](../../sequence_memory/pop100_parents20_hidden128/results/config.json) | 10,000 | 5 | 3/4 | 2/8 | 2/16 | 1/32 | 0/64 |
| [128 leaky, 100 players](../../sequence_memory/leaky_128_trials10_rate001/results/config.json) | 10,000 | 6 | 4/4 | 6/8 | 8/16 | 5/32 | 0/64 |

The first run was configured for 10,000 generations, but the surviving score file contains only 4,289. The leaky champion performed best on lengths 2–5 but failed every tested sequence from length six through ten. The 128-neuron comparison simultaneously added inherited per-neuron leaky updates, fan-in-scaled initialization, reduced mutation probability from 0.1 to 0.001, and doubled trials. It cannot isolate their individual effects. All runs retained the top fifth of players unchanged and reevaluated them each generation.

The redesign made recall easier to measure. N-back removes the response phase, release gesture and exact-sequence requirement, and every output gets many scored positions. Whole-string percentages should never be interpreted as N-back accuracy.

## 4. How the N-back evidence accumulated

### Single delays and the move to simultaneous recall

The [baseline](../baseline/summary.csv), [105-run extension](../extended/verified.csv) and [128-neuron follow-up](../large/verified.csv) showed rapid learning of short delays, sensitivity to seed and variable thinking times. In the extension, pooling multiple settings gave 98.7%, 96.4%, 94.7%, 76.5% and 66.3% on delays 1, 2, 3, 5 and 8. The larger six-run 3-back comparison averaged 93.54% at mutation probability 0.001 versus 82.58% at 0.01.

The [long-delay specialists](../long_delay/comparison.csv) trained one delay at a time for 1,000 generations. On the [new 128-stream replay](single.csv) they averaged 99.99% at 5-back, 87.32% at 8-back, 67.44% at 12-back and 62.66% at 16-back. Longer-delay responses also correlated with adjacent symbols. The two-logit winners never had to retain all shorter delays. The [simultaneous game](../../../games/nback/README.md) instead scores all 32 and ranks by consecutive mastery, then first miss, then overall mean. Deeper outputs still influence selection.

### Reproduction and memory structure

- In the [5,000-generation crossover comparison](../depth32_cross50/report.md), the mean first validation pass at five fell from 2,167 to 1,200 generations. All three crossed populations and two [mutation-only populations](../depth32/report.md) finished at five. Fewer crossed newborns immediately survived selection. The advantage is preliminary and may depend on the stage of training.
- The [neuron investigation](../depth32/structure/report.md) found reproducible lag preferences in 373 of 384 hidden neurons. Perturbing a delay group most strongly affected the next delay group one symbol later across all 15 transitions in each treatment. This supports distributed transfer of recent symbols. Oscillations persisted in some blank-input tests, but their benefit was not established.
- [Continuous-network saturation tests](../depth32_cross50_8h/results/saturation/report.md) found no persistent same-side extreme across the tested post-warm-up periods. In strict ternary, 39–47% of final units stayed constant on sampled streams. Interval bounds proved only 97–120 of 1,152 fixed after 32 symbols. Removing proven nonzero signals from reset broke 1-back in all three. Some fixed units supply useful offsets and may also affect startup. Verify reset behavior before pruning.

### Width, numerical precision and computational cost

- The [width study](../width_fixed4/report.md) found mean learned depths 3.67, 3.33, 1.33 and 1.00 for 64, 128, 256 and 512 hidden neurons after 300 generations. At matched matrix work 64 led. Random founders already exposed multiple delays to probes. Probe depth includes memory present before evolution.
- Four forced ticks cannot alone explain the 256-neuron plateau. The original 128-neuron winner used four, and the current matched comparison favors four for dense Float64 and INT8. The effect depends on architecture and budget.
- The [native INT8 pilot](../int8_native/report.md) roughly halved training time at 128 units. Increasing width to 264 overspent the budget because dense recurrence scales roughly quadratically. [Fused scoring, reused buffers, pooled execution and AVX-VNNI](../int8_native/pool_report.md) improved throughput further. Portable and optimized INT8 are implementations of one model. We checked identical predictions on matched 25-player batches at one and four ticks.
- Sparse connectivity bounds recurrent work approximately linearly in width at fixed fan-in. At small widths, efficient dense vector instructions can still win. The dense 32-output layer alone has twice as many connection slots as a recurrent layer with 16 inputs per neuron.

### Mutation and readout failures

- The 1,024-neuron dense genome selects about 1,086 parameters per child at 0.001 probability. The perturbation scale was about 19 integer units against initial weights around ±3. The [follow-up tests](../rates1024/report.md) showed severe disruption. Lowering every rate at once also starved output exploration. Independent hidden and output budgets yielded 72.9% mean 2-back versus 50.2% for the original setting in the short matched trial.
- [Adaptive global budgets](../adaptive1024_pilot/report.md) drifted toward their lower bound. [Independent adaptive scales](../scales1024/report.md) raised newborn 1-back retention from 60.6% to 72.3% on average without mastering two. The present 128-neuron tests also gave no consistent advantage over standard dense INT8.
- The [sparse pilot](../sparse_pilot/summary.csv) motivated 16 starting inputs and externally controlled counts. Hidden counts scale with the square root of width divided by 128. Output edits stay fixed. The [278-trial sensitivity study](../budget_sensitivity_02/report.md) found promising early 2-back effects from raising recurrent edits from 10 to 12. Only four fresh seeds were tested. Aggressive rewiring sometimes disrupted established solutions, and uniform output edits alone failed to unlock seed 42's seventh delay in 40 generations.
- Doubling all eight counts improved mean overnight sparse depth from 3.67 to 5 entirely through seed 43, whose one-tick lineage received many more generations. It gave no corresponding mean depth improvement in either new fixed-tick test. Preserve both settings as experimental options.
- The strongest direct evidence comes from freezing recurrent state dynamics. [Refitting INT8 output rows](../sparse_h1152_k16_budget2x_8h/results/report.md) lifted the best model from six to ten. [Refitting only two ternary rows](../ternary_strict_h1152_k16_8h/results/report.md) lifted all three strict models from six to seven. These are supervised results. Evolution repeatedly failed to use information already available within its own precision limits.

### Ternary dynamics and hardware

The [33 corrected ternary pilots](../ternary_pilot_v2/report.md) favored sparse strict networks. The new fixed-tick comparison confirms the one-tick result on new seeds. A smaller potential cap plus stronger initial decay helped accumulation again. Full connectivity was poor at the same gain and thresholds. Retuning those for density remains an open test. Invalid pilot folders were excluded.

The [FPGA prototype](../ternary_strict_h1152_k16_8h/fpga/README.md) used an earlier 5-back seed 42 snapshot. Both circuits matched 10,240 reference bits. The parallel design fit the logic count but routing was incomplete. The compact version routed at an estimated 48.03 MHz on the ECP5-85K. At 40 MHz its 1,157 clocks per input translate to about 135 sequences/s before I/O. This is inference-only static timing, without board measurements. The next hardware question is how many parallel engines fit with banked state and fewer output connections.

## 5. What to test next

1. **Prioritize readout evolution.** Compare uniform output edits to assigning half the same total budget to the first failing delay. Include unchanged continuation controls. Measure retention of earlier delays and accuracy on unseen streams, especially for strict seed 42, which was still improving.
2. **Use three benchmarks for different objectives.** Four-tick dense INT8 for fast CPU iteration at 128 neurons, 128-neuron Float64 with evolvable ticks for deepest demonstrated evolved recall, and one-tick strict ternary for hardware-oriented studies. Repeat at larger populations before choosing a long-term default.
3. **Archive champions using multi-stream validation.** Keep final tests untouched. Include matched random founders when attributing probe gains to evolution. Track effective fan-in, constant signals, and earlier-delay regressions. Neither a single high training score nor a probe is proof of deployable evolved recall.

## Reproducibility

Run the modules [matched](../../../players/nback/matched.py), [matched_test](../../../players/nback/matched_test.py) with no argument, then with history and updates separately, [matched_bench](../../../players/nback/matched_bench.py) and [matched_plot](../../../players/nback/matched_plot.py) from the repository root with NumPy, Numba and Matplotlib and single-threaded BLAS. The [original game replay](sequence.py) uses the existing best.json files. All new results are under data/nback/matched_128. Training skips completed jobs. Evaluation overwrites its own summaries.

Separate four-thread speed trials on this host used four randomized repeats, two warm-up generations and five timed generations each, including reproduction, scoring and ranking, excluding checkpoint writes. Reported times are medians. The final timing trials ran separately after the replay analysis finished. The portable dense INT8 timings are in speed.csv. The fresh training jobs ran concurrently, so their logged times should not be used as isolated benchmarks. Five seeds provide a screening comparison, with no formal claim of superiority across training regimes.
