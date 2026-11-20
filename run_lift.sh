set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./activate_repro.sh
python_bin="${LIFT_PYTHON:-.venv/bin/python}"
export CUDA_VISIBLE_DEVICES="${LIFT_GPU:-2}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=2
output="outputs/lift-required"
source_data="data/lift_ph/low_dim_v15.hdf5"
images="data/lift_ph/images_50.hdf5"
source_hash="2067777cb8b532e9263dd09fd6448c41cc31224bb27be4a3b734010ae13eb540"
mkdir -p data/lift_ph "$output"
exec 9>"$output/run.lock"
flock -n 9
if [ ! -f "$source_data" ]; then
    curl -fLsS --connect-timeout 12 --max-time 900 --retry 5 --retry-all-errors -C - \
        'https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/b192ae5/v1.5/lift/ph/low_dim_v15.hdf5' \
        -o "$source_data.partial"
    printf '%s  %s\n' "$source_hash" "$source_data.partial" | sha256sum -c -
    mv "$source_data.partial" "$source_data"
fi
printf '%s  %s\n' "$source_hash" "$source_data" | sha256sum -c -
"$python_bin" -u check_lift_environment.py --source "$source_data" --output "$output"
if [ ! -f "$images" ]; then
    "$python_bin" -u prepare_lift.py --source "$source_data" --output "$images" --report-dir "$output"
fi
for demos in 20 50; do
    directory="$output/act-lift-$demos"
    resume=()
    if [ -f "$directory/last.pt" ]; then
        resume=(--resume "$directory/last.pt")
    fi
    "$python_bin" -u train_lift.py --data "$images" --train-demos "$demos" \
        --steps 5000 --output "$directory" "${resume[@]}"
    evaluation="$directory/eval-final"
    if [ -f "$evaluation/results.json" ]; then
        if "$python_bin" -c 'import json, sys; sys.exit(len(json.load(open(sys.argv[1]))["episodes"]) != 30)' "$evaluation/results.json"; then
            continue
        fi
        mv "$evaluation" "$evaluation.incomplete.$(date +%s%N)"
    fi
    "$python_bin" -u evaluate_lift.py --checkpoint "$directory/best.pt" \
        --output "$evaluation" --episodes 30 --seed 20000 --execute 5 --horizon 400 --hold-steps 5
done
"$python_bin" -u summarize_lift.py --output "$output"
