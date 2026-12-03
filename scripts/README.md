# Pipeline scripts

One config-driven script per pipeline stage, shared by all four studies. Which test cases
a stage loops over comes from the `test_case` config group (`conf/test_case/`), so the
studies differ only in configuration, not in code.

| script | stage |
|---|---|
| `train_npe.py` | Train the neural posterior estimator and log recovery diagnostics. |
| `train_frozen_summary.py` | Retrain an arm's inference networks on its frozen summary networks (studies 2 and 5, RDM). |
| `generate_test_data.py` | Simulate the held-out test datasets for every case. |
| `prior_stats.py` | Dump prior draws, for the prior ranges shown in the figures. |
| `prior_pushforward.py` | Figure of the training prior, the data it generates, and example datasets. |
| `predict_npe.py` | Sample the trained NPE's posterior for every case (one chain per ensemble member). |
| `fit_mcmc_cpu.py` | Fit ground-truth MCMC posteriors: every (chain, dataset) fit spread over all CPU cores. |
| `fit_mcmc_gpu.py` | The same fits on the GPU(s): all (chain, dataset) fits of a block in one `vmap` per device. |
| `check_metrics.py` | RMSE / contraction / calibration against the simulating parameters. |
| `check_summary_stats.py` | Posterior median and 95% credible interval per dataset. |
| `check_robustness.py` | Maximum mean discrepancy between the NPE and MCMC posteriors, per ensemble member. |
| `check_posterior_predictive.py` | Posterior predictive RT quantiles and accuracy. |
| `select_architecture.py` | Pick the best trial of a family's sweep and write it into `conf/architecture/`. |
| `rescore_integrators.py` | Re-score a sweep's checkpoints under several ODE integrators, to choose the sweep's. |
| `convert_hdf5_to_netcdf.py` | One-off migration for artifacts produced before the NetCDF switch. |

## Running

```console
python scripts/train_npe.py       experiment=experiment_1 model=rdm_simple
python scripts/fit_mcmc_cpu.py    experiment=experiment_2 model=rdm_simple_meta
python scripts/check_robustness.py experiment=experiment_4 model=rdm_simple
python scripts/generate_test_data.py experiment=experiment_3 model=rdm_sat
```

`prior_pushforward.py` is the one stage that reads nothing the pipeline produced -- no test
data, no checkpoint -- so it can be run before anything else as a check that a model's prior
generates plausible data, and kept afterwards as `prior_pushforward.png` in the run directory,
the record of what its networks were trained on. It draws the *training* simulator, bands
included, and marks what this study's test cases do to it: the shifted priors of studies 2 and 3
as outlines over the marginals, the bands of studies 5 and 6 on the accuracy and response-time
panels. One figure per experiment/model:

```console
python scripts/prior_pushforward.py experiment=experiment_3 model=rdm_sat_meta
```

Every stage defaults to an **ensemble** of NPEs (`ensemble_size=5`); nothing has to be passed for
that. `approximator.ensemble_size=<n>` changes the member count, and
`approximator=continuous_approximator` falls back to a single network — which only the
architecture sweep does. See the "NPE ensembles" section of `CLAUDE.md`.

The sweep is the one stage run with `--multirun`, and on the cluster with `slurm/sweep.sh`
rather than `slurm/submit.sh`. There is **one sweep per model family** — the RDM and the LBA are
different forward models, while the variants within a family differ only in a prior, a design or
a data band and share their family's architecture:

```console
python scripts/train_npe.py --multirun sweeper=optuna approximator=continuous_approximator \
    experiment=experiment_2 model=rdm_simple_meta
python scripts/select_architecture.py rdm_simple_meta
```

The sweep is hosted on the family's **full-varying** arm (`<family>_simple_meta` under
experiment_2), not on its plainest fixed-prior model. One architecture serves every arm, and the
fixed-prior task is a strict sub-problem of the varying one, so selecting on a fixed arm risks
under-capacity on the varying ones — degradation that would be read as study 2's result rather
than as an artifact. `slurm/sweep.sh` also scores the objectives on `diag_batch_size=1000` rather
than the 100 every study trains with. Nothing is scored outside the swept model's own training distribution:
the meta simulator draws `drift_slope_loc` per batch element, so a diagnostic batch already
averages over the whole trained range, and `diag_num_obs` stays inside the design simulator's
grid. See the header of `slurm/sweep_all.sh`.

`conf/sweeper/optuna.yaml` keys the Optuna study and its database on `architecture_family`, so
every RDM model lands in `multirun/train_npe_trials_rdm.db` and every LBA model in the `_lba`
one. `select_architecture.py` then reads that study and overwrites
`conf/architecture/<family>.yaml`, which every model of the family composes — so the experiments
train at the selected architecture with no flags to remember, and nothing is copied by hand.
`slurm/sweep.sh` runs both commands in one job; `slurm/sweep_all.sh` submits the two families.

Selection from the three-objective Pareto front is `sweeper.select_best_trial`: min-max normalize
each objective over the completed trials, flip the maximized one, and take the front member
closest to the ideal point. `--weights` privileges an objective, `--dry-run` prints the config
instead of writing it.

Any `conf/**/*.yaml` key can be overridden on the command line. `fit_mcmc_cpu.py` accepts
`case=<key>` to fit a single test case (e.g. `case=sample_size_50`); by default it fits all
of them in one job.

`fit_mcmc_cpu.py` is the one stage that wants **cores rather than a GPU**, and it uses as many
as it is given. Every chain of every dataset is an independent fit, and the
`num_chains * num_datasets` of them are dealt out over the host CPU, which is split into one JAX
device per available core before JAX starts (`src/cpu_devices.py`; `MCMC_NUM_CPU_DEVICES`
overrides the count). A simulated case is 400 fits, so up to 400 cores shorten it;
`slurm/submit_all.sh` asks for a full 192-core genoa node (`MCMC_CPUS` overrides that).

Budget for it anyway. A CPU core is far slower per leapfrog step than the GPU this used to run
on, and the fits a core holds advance in lockstep, each step waiting for the deepest trajectory
among them. Warm-up also got harder, not just more numerous: chains now start from
draws out of the prior rather than from one hand-placed vector, and a prior draw can land
somewhere stiff. On a four-dataset toy fit that was 140 s against 89 s for the same budget from
a fixed start — the price of a diagnostic that can fail.

So check `timing/fit_mcmc.csv` from a small case (`case=<key>`) against `slurm/submit.sh`'s
`--time` before submitting a whole study, and split a case across jobs with `case=` if a block
does not fit.

Note that `hydra.run.dir` includes `hydra.job.override_dirname`, so **a stage must be given
the same overrides as the stage that produced its inputs** — otherwise it will look for the
trained model or the NPE samples in a different directory.

On the cluster, use `slurm/submit.sh` rather than calling these directly (and `slurm/sweep.sh`
for the architecture sweep).
