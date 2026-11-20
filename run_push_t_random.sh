set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./activate.sh
export CUDA_VISIBLE_DEVICES="${PUSH_T_RANDOM_GPU:-1}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=2

if [ ! -f data/push_t_random/images_120.hdf5 ]; then
    python -u collect_push_t_random.py
fi
resume_arguments=()
current_step=0
if [ -f outputs/act-push-t-random-120/last.pt ]; then
    resume_arguments=(--resume outputs/act-push-t-random-120/last.pt)
    current_step=$(python -c 'import torch; print(torch.load("outputs/act-push-t-random-120/last.pt", map_location="cpu", weights_only=False)["step"])')
fi
if [ "$current_step" -lt 20000 ]; then
    python -u train_lift.py --data data/push_t_random/images_120.hdf5 \
        --output outputs/act-push-t-random-120 --steps 20000 --train-demos 120 \
        "${resume_arguments[@]}"
fi
if [ ! -f outputs/act-push-t-random-120/eval/results.json ]; then
    python -u evaluate_lift.py --checkpoint outputs/act-push-t-random-120/best.pt \
        --output outputs/act-push-t-random-120/eval --episodes 30 --seed 40000 \
        --execute 1 --hold-steps 20
fi
