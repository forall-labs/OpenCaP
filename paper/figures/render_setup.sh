#!/usr/bin/env bash
# Colab runtime setup for replay_render.py: CaP-X with the robosuite extra and
# the three patches the corpus was collected under, plus the PyRoKi IK server
# the privileged API calls. No language model and no vLLM: replays execute
# stored programs verbatim. Mirrors scripts/bootstrap_colab.sh minus vLLM.
set -uo pipefail
CAPX=/content/cap-x
pip install -q uv
[ -d "$CAPX/.git" ] || git clone -q https://github.com/capgym/cap-x "$CAPX"
cd "$CAPX" || exit 1
for m in sam3 contact_graspnet_pytorch verl curobo robosuite \
         LIBERO-PRO libero_dependencies/robosuite; do
  git submodule update --init --depth 1 "capx/third_party/$m" >/dev/null 2>&1
done
set -o pipefail
# --frozen: install exactly the lockfile. uv >= 0.13 re-resolves it otherwise,
# and the re-resolution fails on the cp312-only flash-attn wheel URL.
if uv sync --frozen --extra robosuite > /content/sync.log 2>&1; then echo "[ok] cap-x venv"; else
  echo "[FAIL] uv sync"; tail -20 /content/sync.log; exit 1; fi
cd /content/OpenCaP || exit 1
python3 -u scripts/patch_seeding.py "$CAPX" || exit 1
python3 -u scripts/patch_exec_globals.py "$CAPX" || exit 1
python3 -u scripts/patch_prompt_fix.py "$CAPX" || exit 1

up() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
if ! up 8116; then
  ( cd "$CAPX" && setsid nohup uv run --no-sync python -c \
    "from capx.serving.launch_pyroki_server import main; main(robot='panda_description', target_link='panda_hand', port=8116)" \
    > /content/pyroki.log 2>&1 < /dev/null & )
  for i in $(seq 1 60); do sleep 5; up 8116 && { echo "[ok] pyroki after ~$((i*5))s"; break; }; done
  up 8116 || { echo "[FAIL] pyroki"; tail -20 /content/pyroki.log; exit 1; }
fi
echo SETUP_OK
