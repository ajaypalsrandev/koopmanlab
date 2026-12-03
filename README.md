# Data Driven Nonlinear Dynamics

I compared five models for forecasting a damped pendulum from its angle and angular velocity. On held-out trajectories, EDMD gave the lowest 10-second rollout error for small swings. The MLP gave the lowest rollout error for broad motion. Each result held across three dataset seeds.

[Final report](docs/final_report.md) · [Held-out results by model and seed](docs/benchmarks/final/test/summary.md)

## Physical model

We represent the pendulum state as

```text
x(t) = [theta(t), omega(t)]
```

with dynamics

```text
dtheta/dt = omega
domega/dt = -(g/L) sin(theta) - b omega
```

This is implemented in the system model and numerically integrated with SciPy.

## Repository layout

- `src/data_driven_nonlinear_dynamics/` contains the simulator, dataset construction, models, and metrics.
- `scripts/` contains the training and evaluation entry points.
- `docs/` contains the final report, earlier validation reports, and benchmark results.
- `results/` holds locally generated checkpoints and simulation figures.
- `tests/` covers the simulator, trajectory splits, model behavior, training losses, and evaluation.

## Key modules

### Pendulum simulation

The core dynamics live in `src/data_driven_nonlinear_dynamics/systems/pendulum.py`.

- `PendulumParameters` defines the physical settings.
- `pendulum_rhs` returns the first-order state derivative.
- `simulate_pendulum` integrates the system with `solve_ivp`.
- `mechanical_energy` computes total energy for checking physical behavior.

### Dataset construction

The trajectory generation workflow is implemented in
`src/data_driven_nonlinear_dynamics/data/generate_dataset.py`.

- `create_trajectories` samples random initial conditions and simulates rollouts.
- `create_transition_matrices` builds the DMD snapshot matrices `X` and `Y`.
- `split_trajectories` divides data into train, validation, and test sets.

### DMD model

The linear dynamics baseline is implemented in `src/data_driven_nonlinear_dynamics/models/dmd.py`.

- `fit_matrix(X, Y)` learns the matrix by solving the least-squares problem
  `Y ≈ A X` using the pseudoinverse.
- `predict_one_step(A, states)` computes a single-step prediction.
- `rollout(A, initial_state, num_steps)` recursively advances the model.

### Evaluation

The metrics used for comparing true and predicted trajectories are in
`src/data_driven_nonlinear_dynamics/evaluation/metrics.py`.

- `mean_square_error` computes a global scalar error.
- `error_by_time` measures the MSE per time step, which is useful for plotting
  error growth over a rollout horizon.

## Current workflows

### 1. Run the pendulum overview

```bash
python scripts/run_pendulum.py
```

This saves plots to `results/` and prints a short numerical summary, including
initial and final energy values.

### 2. Train the DMD baseline

```bash
python scripts/train_dmd.py
```

This script:

- generates randomized pendulum trajectories,
- splits them into train/validation/test sets,
- fits a DMD matrix `A`,
- prints the matrix and its eigenvalues.

### 3. Evaluate the DMD model

```bash
python scripts/evaluate_dmd.py
```

This script fits separate DMD matrices for small-angle and broad-motion data and
evaluates all validation trajectories. It saves metrics, representative and
worst-case predictions, and error curves under `docs/benchmarks/dmd/`, organized
by regime and seed. It runs one seed at a time, as set in `small_config`.

### 4. Compare DMD and EDMD

```bash
python scripts/evaluate_edmd.py
```

This compares both models on identical data for seeds 42, 43, and 44 in both
regimes, using validation data only. Metrics, comparison figures, and a summary
across seeds are saved under `docs/benchmarks/edmd/`. Full prediction archives
are saved locally and ignored by Git. Use `--seeds 42` for a single-seed run.
See the [evaluation guide](docs/EDMD_EVALUATION.md) for output details.

### 5. Train and evaluate an MLP against the baselines

```bash
python scripts/train_mlp.py --regime small_angle
python scripts/evaluate_mlp.py --regime small_angle
```

Use `--regime broad_motion` on both commands for the broader initial-condition
ranges. Both scripts default to small-angle motion, dataset seed 42, model seed
42, and 100 epochs. Use matching `--seed`, `--model-seed`, and `--epochs` options
to select another experiment. Evaluation compares MLP, DMD, and EDMD on the same
validation split without retraining the MLP.

Checkpoints live under `results/mlp/`; evaluation artifacts live under
`docs/benchmarks/mlp/`. Both are organized by regime, dataset seed, model seed,
and training epochs. Evaluation adds a checkpoint identifier to preserve distinct
models. See the [MLP evaluation guide](docs/MLP_EVALUATION.md) for the full layout,
existing results, and custom checkpoint paths.

### 6. Run the tests

```bash
python -m unittest discover -s tests -v
```

## Reproduce the held-out benchmark

After installing the dependencies below, run these commands from the repository root. On a fresh checkout, the first three commands create the neural checkpoints under `results/`. If the matching checkpoints are already available, use the fourth command directly.

```bash
python scripts/train_mlp.py --regime small_angle --seed 42
python scripts/train_koopman.py --regime small_angle --seed 42
python scripts/train_koopman.py --regime small_angle --seed 42 --rollout-horizon 10
python scripts/evaluate_benchmark.py --regime small_angle --seed 42 --split test
```

The default training budget is 100 epochs and the model seed is 42. For the full benchmark, run the same sequence for both `small_angle` and `broad_motion` and each dataset seed in `42, 43, 44`. The evaluator fits DMD and EDMD on training data, loads the three neural checkpoints, and writes each test comparison under `docs/benchmarks/final/test/`. The [test summary](docs/benchmarks/final/test/summary.md) links all six published comparisons.

## Scope

The completed pendulum benchmark covers simulation, physical checks, DMD, EDMD, the MLP, learned Koopman dynamics, short-rollout training, and held-out evaluation. The original research roadmap also proposed noise and distribution-shift experiments, latent-dimension sweeps, a Duffing oscillator benchmark, and a separate demonstration. Those remain future work.

## Getting started

The reported scores were verified with Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, Matplotlib 3.9.4, and PyTorch 2.8.0.

On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
pip install -r requirements.txt
```

Then run the project workflow described above.
