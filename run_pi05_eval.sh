#!/bin/bash
set -euo pipefail
cd ~/SimplerEnv-OpenVLA
export DISPLAY=""

OPENPI_ROOT="$HOME/openpi"
CKPT_PATH="$OPENPI_ROOT/checkpoints/pi05_google_robot/S1_confounded/9999"
SAVE_DIR="output/results_v2/pi05_confounded_S1"
SERVE_PORT=8000

# Start policy server with openpi venv
echo "[S1] Starting policy server..."
source "$OPENPI_ROOT/.venv/bin/activate"
cd "$OPENPI_ROOT"
python scripts/serve_policy.py --port $SERVE_PORT \
    policy:checkpoint \
    --policy.config pi05_google_robot \
    --policy.dir "$CKPT_PATH" &
SERVER_PID=$!
cd ~/SimplerEnv-OpenVLA

echo "[S1] Waiting for server (PID $SERVER_PID)..."
for i in $(seq 1 120); do
    if python3 -c "import socket; s=socket.socket(); s.settimeout(1); s.connect(('localhost', $SERVE_PORT)); s.close()" 2>/dev/null; then
        echo "[S1] Server ready after ${i}s"
        break
    fi
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo "[S1] ERROR: Server died"
        exit 1
    fi
    sleep 1
done

# Eval with simpler-rawr
echo "[S1] Running eval (50 trials x 2 conditions)..."
source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
conda activate simpler-rawr
export DISPLAY=""
python -u eval_simplerenv.py \
    --model pi05 \
    --task S1 \
    --condition both \
    --n-episodes 50 \
    --save-dir "$SAVE_DIR" \
    --seed 42 \
    --pi05-port $SERVE_PORT

kill $SERVER_PID 2>/dev/null || true
wait $SERVER_PID 2>/dev/null || true
echo "[S1] Eval complete!"
