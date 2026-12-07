# Sequence memory: experiment report

## Findings

Evolution improved short-sequence performance, but the experiments did not demonstrate reliable recall of longer sequences. Increasing the network from 64 to 512 hidden neurons did not improve performance in the runs conducted. The long-run comparison uses one seed per size, so it is not enough to establish which size is generally better.

The best player observed in each 1,000-generation run reached level 5 but passed none of its five level-5 trials. Exhaustive testing of those two players showed that their high training ranks did not translate into reliable recall of all shorter sequences.

## Setup and interpretation

Unless otherwise stated, experiments used two indicators, a population of 100, the top 50 players as parents, five trials per level, three passes required to advance, a response timeout factor of 4, mutation rate 0.1 and mutation scale 0.3. The recurrent network stores continuous hidden activations between ticks and resets them between trials.

**Level reached** is the level at which a player failed to meet the advancement threshold; it is not necessarily a level passed. Training sequences are randomly sampled. Five trials per level give a noisy estimate of ability, and the runner does not preserve elite genomes unchanged. Exhaustive recall tests evaluate every binary sequence of the stated length and are separate from selection.

The accelerated experiments used NumPy for the same network equations and mutation procedure. Floating-point summation differences can cause evolutionary runs to diverge. The `data` directory is ignored by Git, so the linked artifacts are local experiment outputs.

## 64 neurons: 50 generations

With seed 42, mean level reached increased from **1.25** in generation 1 to **1.75** in generation 50. Players reaching level 2 or higher increased from 22 to 69 out of 100; those reaching level 3 or higher increased from 3 to 6. The best training result was generation 41: level 4, with 1/5 passes at that level.

This run and the first 50 generations of the later 1,000-generation 64-neuron run use the same configuration and seed; they are not independent replicates.

[Original report](../../data/sequence_memory/report.md) · [Plot](../../data/sequence_memory/performance.png) · [Metrics](../../data/sequence_memory/performance.csv) · [Generation winners' genomes](../../data/sequence_memory/best_genomes.json)

## 64 neurons: 1,000 generations

The seed-42 run increased mean level reached from **1.25** in generation 1 to **2.15** in generation 1,000. Across the last 100 generations, mean level reached averaged **2.32**, and an average of **34.9/100** players reached level 3 or higher. The best training result occurred at generation 438: level 5, with 0/5 passes at that level.

The generation-438 winner was tested against all binary sequences of each length:

| Sequence length | Correct | Accuracy |
|---:|---:|---:|
| 1 | 2 / 2 | 100% |
| 2 | 2 / 4 | 50% |
| 3 | 2 / 8 | 25% |
| 4 | 2 / 16 | 12.5% |
| 5 | 2 / 32 | 6.25% |

[Original report](../../data/sequence_memory_1000/report.md) · [Plot](../../data/sequence_memory_1000/performance.png) · [Metrics](../../data/sequence_memory_1000/performance.csv) · [Generation winners' genomes](../../data/sequence_memory_1000/best_genomes.json)

## Network size: 20-generation comparison

Networks with 64, 128, 256 and 512 hidden neurons were each run for 20 generations with seeds 42, 43 and 44. The table averages generations 11–20 across the three seeds. Mean level is a population measure; recall accuracy is the exhaustive score of each generation's training winner, not the whole population.

| Hidden neurons | Mean level reached | Length 1 recall | Length 2 recall | Length 3 recall | Length 4 recall |
|---:|---:|---:|---:|---:|---:|
| 64 | 1.577 | 78.3% | 35.8% | 10.8% | 2.5% |
| 128 | 1.551 | 75.0% | 36.7% | 8.3% | 1.2% |
| 256 | 1.482 | 66.7% | 37.5% | 5.0% | 1.7% |
| 512 | 1.461 | 68.3% | 40.0% | 6.2% | 1.2% |

This short comparison showed no consistent advantage from larger networks. Training sequences differed between runs as players progressed through different numbers of trials; 20 generations cannot establish long-run convergence.

[Original report](../../data/sequence_memory_size_study/report.md) · [Comparison plot](../../data/sequence_memory_size_study/comparison.png) · [Metrics](../../data/sequence_memory_size_study/metrics.csv) · [Study script and saved genomes](../../data/sequence_memory_size_study/)

## 512 neurons: 1,000 generations

The seed-42 run increased mean level reached from **1.26** in generation 1 to **1.77** in generation 1,000. Across generations 901–1,000, mean level reached averaged **1.88**, and an average of **12.0/100** players reached level 3 or higher. The best training result occurred at generation 687: level 5, with 0/5 passes at that level.

The generation-687 winner's exhaustive scores were **1/2** at length 1, **2/4** at length 2, **3/8** at length 3 and **1/16** at length 4. Across the last 100 generations, generation winners averaged **12.4%** accuracy at length 3 and **0.9%** at length 4. The run took approximately **149 minutes**.

Compared with the 64-neuron run, the 512-neuron run had lower population averages over the final 100 generations. Both reached level 5 at least once. Different sampled trials and the single long-run seed limit the strength of this comparison.

[Original report](../../data/sequence_memory_512_1000/report.md) · [Plot](../../data/sequence_memory_512_1000/performance.png) · [Metrics](../../data/sequence_memory_512_1000/metrics.csv) · [Best training-ranked genome](../../data/sequence_memory_512_1000/best_generation_0687.npz)

## Suggested follow-up

- Evaluate saved winners and representative populations on the same exhaustive short-sequence sets, and use held-out randomly generated sequences for longer lengths.
- Increase the number of trials per level or use shared evaluation sequences to reduce selection noise; compare several seeds before attributing differences to network size.
- Investigate mutation settings and selection pressure as network size changes. Larger networks have more weights under the same per-weight mutation rate.
