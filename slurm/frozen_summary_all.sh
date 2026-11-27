#!/bin/bash
#
# Freeze the summary networks of every RDM arm of studies 2 and 5, retrain the inference
# networks on top of them, and score the result against MCMC: three dependent jobs per arm,
# `train_frozen_summary`, then `predict_npe`, then `check_robustness`.
#
#   ./slurm/frozen_summary_all.sh                    # both studies
#   ./slurm/frozen_summary_all.sh experiment_5       # one of them
#   DRY_RUN=1 ./slurm/frozen_summary_all.sh          # print without submitting
#
# Every chain runs under its study's reference model, the arm whose training covers every test
# case: `rdm_simple_meta` (the whole drift-slope grid) for study 2, `rdm_simple_meta_acc_full`
# (every accuracy bin) for study 5. So the new inference networks train on the reference's
# simulator and are scored against its test data and MCMC fits. `frozen_summary_from=<arm>`
# names the arm whose summary networks are frozen, and gives the chain a run directory of its
# own:
#
#   outputs/<experiment>/<reference>/<inference-method>/frozen_summary_from=<arm>/
#
# Each study's list includes the reference itself: retraining its inference networks on its own
# summary networks is the control the other arms are read against. See the header of
# scripts/train_frozen_summary.py for how to read the result.
#
# Not rows of slurm/jobs.tsv, which takes no overrides and holds what the paper's main results
# are built from. Needs, from jobs.tsv, every listed arm's `train_npe` and the reference's
# `generate_test_data` and `fit_mcmc_cpu`.
#
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

experiment_filter=${1:-}

declare -A reference=(
    [experiment_2]=rdm_simple_meta
    [experiment_5]=rdm_simple_meta_acc_full
)

declare -A arms=(
    [experiment_2]="rdm_simple_lower rdm_simple_medium rdm_simple_upper rdm_simple_meta_lower rdm_simple_meta_upper rdm_simple_meta"
    [experiment_5]="rdm_simple_meta_acc_low rdm_simple_meta_acc_medium rdm_simple_meta_acc_high rdm_simple_meta_acc_full"
)

# submit <job name> <job id to wait for, or ''> <stage> <experiment> <model> <override>
# Prints the new job's id, for the next stage to wait on.
submit() {
    local name=$1 after=$2
    shift 2

    local opts=(--parsable --job-name="$name")
    [ -n "$after" ] && opts+=(--dependency="afterok:${after}")

    if [ -n "${DRY_RUN:-}" ]; then
        echo "sbatch ${opts[*]} $here/submit.sh $*" >&2
        echo "${name}"
    else
        local id
        id=$(sbatch "${opts[@]}" "$here/submit.sh" "$@")
        echo "${id%%;*}"
    fi
}

for experiment in experiment_2 experiment_5; do
    [[ -n "$experiment_filter" && "$experiment" != "$experiment_filter" ]] && continue

    model=${reference[$experiment]}

    for arm in ${arms[$experiment]}; do
        override="frozen_summary_from=${arm}"

        train=$(submit "frozen_train_${arm}" "" train_frozen_summary "$experiment" "$model" "$override")
        predict=$(submit "frozen_predict_${arm}" "$train" predict_npe "$experiment" "$model" "$override")
        check=$(submit "frozen_check_${arm}" "$predict" check_robustness "$experiment" "$model" "$override")

        echo "${experiment} ${arm}: ${train} -> ${predict} -> ${check}"
    done
done
