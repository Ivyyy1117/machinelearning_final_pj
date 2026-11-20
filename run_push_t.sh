set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./activate.sh
export CUDA_VISIBLE_DEVICES="${PUSH_T_GPU:-2}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=2
if [ ! -f data/push_t/images_50.hdf5 ]; then
    python -u collect_push_t.py
fi
resume_arguments=()
current_step=0
if [ -f outputs/act-push-t-50/last.pt ]; then
    resume_arguments=(--resume outputs/act-push-t-50/last.pt)
    current_step=$(python -c 'import torch; print(torch.load("outputs/act-push-t-50/last.pt", map_location="cpu", weights_only=False)["step"])')
fi
if [ "$current_step" -lt 5000 ]; then
    python -u train_lift.py --data data/push_t/images_50.hdf5 \
        --output outputs/act-push-t-50 --steps 5000 "${resume_arguments[@]}"
fi
if [ "$current_step" -lt 15000 ]; then
    python -u train_lift.py --data data/push_t/images_50.hdf5 \
        --output outputs/act-push-t-50 --steps 15000 \
        --resume outputs/act-push-t-50/last.pt --learning-rate 0.00003
fi
python -u evaluate_lift.py --checkpoint outputs/act-push-t-50/best.pt \
    --output outputs/act-push-t-50/eval-dev --episodes 10 --seed 20000 --execute 1 --hold-steps 20
