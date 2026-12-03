# Predicting damped pendulum motion from data

I compared five models on two questions. Given a pendulum’s angle and angular velocity, how accurately can a model predict the next 0.02 seconds? Given only the starting state, how accurately can it predict the next 10 seconds?

On held-out trajectories, extended dynamic mode decomposition (EDMD) gave the lowest average one-step error in both motion regimes. It also gave the best 10-second forecasts for small swings. For broader motion, a multilayer perceptron (MLP) had the lowest rollout error on every dataset seed. Choosing a model using one-step error alone would have led me to pick EDMD for both regimes.

## System and models

I simulated a one-meter pendulum with gravity of 9.81 m/s² and damping of 0.1 s⁻¹. Its state is angle θ and angular velocity ω. The acceleration is −9.81 sin(θ) − 0.1ω. For small swings, sin(θ) is close to θ, so a linear model has a physical reason to work well. Larger swings test how well each model captures the nonlinear restoring force and the variation in swing period.

- **Dynamic mode decomposition (DMD)** fits a two-by-two matrix to consecutive states by least squares. Each forecast step multiplies the current state by this matrix.
- **EDMD** fits a linear update to five features (θ, ω, sin(θ), cos(θ), and a constant). Including sin(θ) gives the model direct access to the nonlinear term in the acceleration. During a rollout it advances all five features and reads out θ and ω.
- **MLP** learns a nonlinear mapping from one state to the next. During a rollout, its previous prediction becomes its next input.
- **Learned Koopman** uses an encoder to map each state to four learned coordinates. A matrix advances those coordinates, and a decoder maps them back to angle and velocity. I trained it to reconstruct the current state, predict the next state, and match the encoded next state after one matrix update. For a rollout, it encodes the initial state once.
- **10-step Koopman** uses the same architecture and adds the mean prediction error over ten successive latent updates. This lets me test whether training on short forecasts improves longer ones.

## Experiment

For small-angle motion, I sampled initial angles uniformly from −0.5 to 0.5 rad and initial velocities from −0.5 to 0.5 rad/s. For broad motion, I used −2.5 to 2.5 rad and −2 to 2 rad/s. I trained and evaluated each model within the same regime.

For each regime and dataset seed (42, 43, and 44), I generated 200 trajectories and split them by whole trajectory, with 140 for training, 30 for validation, and 30 for testing. Every model saw the same test trajectories within a run. The neural models used training-set normalization, a fixed initialization seed of 42, and a budget of 100 epochs. I selected each checkpoint by its lowest one-step validation prediction error.

I scored predictions in the original state units. **One-step MSE** uses the simulated state as input at every step. **Rollout MSE** starts from the initial condition and averages error over all 500 forecast steps. Both scores average squared angle and angular-velocity errors, so they depend on the units and scales of both quantities.

## Held-out results

Values are the mean ± sample standard deviation of the three dataset-seed scores. Lower is better.

| Model | Small-angle one-step | Small-angle rollout | Broad-motion one-step | Broad-motion rollout |
|---|---:|---:|---:|---:|
| DMD | 3.54e−8 ± 5.18e−9 | 0.000357 ± 0.000059 | 3.51e−4 ± 7.01e−5 | 2.449 ± 0.393 |
| EDMD | **1.21e−10 ± 1.77e−11** | **0.000348 ± 0.000056** | **6.73e−7 ± 8.31e−8** | 2.210 ± 0.279 |
| MLP | 5.43e−8 ± 1.14e−8 | 0.001298 ± 0.00113 | 9.13e−7 ± 2.28e−7 | **0.297 ± 0.297** |
| Learned Koopman | 4.55e−7 ± 1.30e−7 | 0.000456 ± 0.000056 | 9.82e−6 ± 2.99e−6 | 2.416 ± 0.293 |
| 10-step Koopman | 7.20e−7 ± 1.73e−7 | 0.000505 ± 0.000201 | 1.53e−5 ± 1.16e−6 | 2.516 ± 0.355 |

For small swings, DMD came within about 2% of EDMD’s mean rollout MSE. Both learned Koopman models also beat the MLP on rollouts on all three seeds, even though the MLP predicted individual steps more accurately than either one. For broad motion, the MLP’s mean rollout MSE was about one-seventh of EDMD’s. The MLP’s error varied across datasets, but its rollout ranking held on every seed. [Per-seed test results](benchmarks/final/test/summary.md)

## What happened during Koopman rollouts?

I added the 10-step loss after seeing the original model make accurate individual predictions and then drift during a rollout. On broad-motion validation trajectories, training on ten steps reduced the mean error at 0.2 seconds from 0.0209 to 0.000537. It improved that score on all three seeds. The benefit weakened over longer forecasts, and the 10-step model had a slightly higher mean full-rollout error than the original on the final test sets in both regimes. [Broad-motion validation results](benchmarks/koopman/broad_motion/summary_seeds_42_43_44.md)

![Simulated and predicted pendulum angles over ten seconds. The small-angle prediction follows the simulation closely. For broad motion, successive predicted peaks arrive later than the simulated peaks.](benchmarks/koopman/small_angle/representative_rollouts.png)

*Validation trajectories from the 10-step model. In each regime I used the trajectory ranked 45th of 90 by rollout MSE. The panels have different angle scales.*

I estimated the oscillation period from consecutive downward crossings through zero angle. For the 10-step model, the median absolute period error was 0.007 seconds for small swings and 0.183 seconds for broad motion. In broad motion, the middle 80% of simulated periods spanned 2.02–2.56 seconds, while the model’s predictions spanned 2.20–2.32 seconds. This helps explain the widening gap between turning points in the figure. The forecast also overestimates the size of later swings in that example. [Period measurements](benchmarks/koopman/small_angle/summary_seeds_42_43_44.md)

## Conclusion and limits

For this pendulum, I would use EDMD for small swings and the MLP for 10-second forecasts of broad motion. The learned Koopman models handled small-angle timing well. Their narrower range of predicted periods made broad-motion forecasts harder to sustain.

I tested one simulated system, a single four-dimensional latent representation, and one neural initialization seed. The three dataset seeds measure sensitivity to the sampled trajectories. A follow-up I would run is to select neural checkpoints by validation rollout error and repeat the comparison on a fresh test set. That would directly test how much the choice of checkpoint metric contributes to long-horizon performance.

## Reproducing a comparison

With the saved checkpoints available, run the following from the project root to score all five models on one held-out dataset.

```bash
python scripts/evaluate_benchmark.py --regime small_angle --seed 42 --model-seed 42 --epochs 100 --split test
```

The README includes setup and checkpoint-generation commands for a fresh checkout. [Reproduction instructions](../README.md#reproduce-the-held-out-benchmark)
