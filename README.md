# How Far Should Credit Travel?

**Exact Gradient Risk at Swarm Initialization**
Ronak Patel · Avon Labs · ronak@avonlabs.com

Read [the paper](paper/main.pdf) or inspect [its LaTeX source](paper/main.tex).
The paper derives the first-update risk of local, global, clamped and
action-marginalized credit. It separates a Gaussian direction test from
a simultaneous-action ring with pair interactions.

## Reproduce

Start in the repository root. The tested environment used Python 3.14.8,
NumPy 2.5.5, SciPy 1.18.1, SymPy 1.14.0, Matplotlib 3.11.2 and
Tectonic 0.17.0. No datasets, model downloads or pretrained weights are
needed. Tectonic needs its TeX bundle available. The numerical run is offline.

Verify the distributed files first. Save the manifest before replay because
the script refreshes it.

```sh
sha256sum -c SHA256SUMS.txt
mkdir -p .cache
cp SHA256SUMS.txt .cache/original.sha256
python -B scripts/verify_and_run.py
SOURCE_DATE_EPOCH=1797768000 tectonic paper/main.tex
sha256sum -c .cache/original.sha256
pdfinfo paper/main.pdf
```

The Python script regenerates the JSON and the two PDF figures. It includes
the current paper PDF in the manifest if present. After editing and rebuilding
the paper, refresh the manifest with the following command.

```sh
python -B -c 'from scripts.verify_and_run import manifest; manifest()'
```

The fixed epoch makes PDF timestamps repeatable. Different numerical
libraries, fonts or TeX bundles can change file hashes. The script checks
the simulated results against analytic values and the rounded table entries
against the source. The numerical checks supplement the proofs.

## What to inspect

- [Results](data/results.json) include the seed, parameters, 960 branching
  checks summarized by count, Gaussian tests, inverse budgets, predicted and
  measured single-episode squared SNR, and the entire risk curve for each batch.
  Index zero of each radius array is the focal node alone. Training curve
  index zero precedes the first update. Each final array contains 128 runs.
- [Initialization figure](figures/frontier.pdf) shows the predictions, Monte
  Carlo estimates and optimal radii. Each size uses 1,048,576 episodes
  shared across the batch partitions. The spatial estimator uses the
  unweighted sum of observed node rewards within a ball.
- [Training figure](figures/training.pdf) compares six methods on paired
  random draws. Both actor and fitted critic start at zero. The clamp and
  exact critic use the true model. The radius selection uses known scales.
  The fitted critic sees actions, edges and aggregate rewards.
- [Verification script](scripts/verify_and_run.py) includes symbolic
  identities, exhaustive small games, threshold and minimax checks, Gaussian
  quadrature, training and figure generation. The ring simulator evaluates
  the terminal linear map directly, equivalent to relaying each labeled
  action along shortest paths and deduplicating arrivals.

## Scope

The exact sign budget applies to aggregate-only Gaussian feedback.
The closed-form branching rule assumes a specified signal and noise scale.
The interacting ring uses its own covariance calculation. The radius that
minimizes gradient error at initialization can yield a smaller final return
at a fixed learning rate. No claim of general convergence or priority is made.
