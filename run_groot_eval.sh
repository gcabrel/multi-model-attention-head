#!/bin/bash
set -e

# Start GR00T inference server in background
echo "Starting GR00T server..."
source /home/ubuntu/Isaac-GR00T/.venv/bin/activate
cd /home/ubuntu/SimplerEnv-OpenVLA
PYTHONPATH=/home/ubuntu/Isaac-GR00T:$PYTHONPATH python groot_inference_server.py --checkpoint /home/ubuntu/Isaac-GR00T/checkpoints/groot_S1_v2 --port 9999 &
SERVER_PID=$!

# Wait for server to be ready
echo "Waiting for server to start..."
for i in $(seq 1 120); do
    if ss -tlnp | grep -q 9999; then
        echo "Server ready (waited ${i}s)"
        break
    fi
    sleep 1
done

# Run eval in simpler-rawr env
echo "Starting evaluation..."
source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
conda activate simpler-rawr
export DISPLAY=""
python -u eval_groot_simplerenv_v2_tcp.py \
    --checkpoint /home/ubuntu/Isaac-GR00T/checkpoints/groot_S1_v2 \
    --task S1 --condition both --n-episodes 50 \
    --save-dir output/results_v2/groot_confounded_S1 \
    --seed 42 --server-port 9999

echo "Eval complete. Stopping server..."
kill $SERVER_PID 2>/dev/null
wait $SERVER_PID 2>/dev/null
echo "Done!"
