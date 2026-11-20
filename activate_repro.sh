export ROBOTICS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PIP_CACHE_DIR="$ROBOTICS_ROOT/.cache/pip"
export XDG_CACHE_HOME="$ROBOTICS_ROOT/.cache"
export TORCH_HOME="$ROBOTICS_ROOT/.cache/torch"
export HF_HOME="$ROBOTICS_ROOT/.cache/huggingface"
export TMPDIR="$ROBOTICS_ROOT/.tmp"
mkdir -p "$PIP_CACHE_DIR" "$TORCH_HOME" "$HF_HOME" "$TMPDIR"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONPATH="$ROBOTICS_ROOT:$ROBOTICS_ROOT/third_party/robosuite:$ROBOTICS_ROOT/third_party/act:$ROBOTICS_ROOT/third_party/act/detr${PYTHONPATH:+:$PYTHONPATH}"
