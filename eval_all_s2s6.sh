#!/bin/bash
set -e
cd ~/SimplerEnv-OpenVLA
export DISPLAY=""

GROOT_ROOT=~/Isaac-GR00T
OPENPI_ROOT=~/openpi
RESULT_ROOT=output/results_v3
N_EPISODES=50
SEED=42

# =====================================================================
# GR00T eval S2-S6 (TCP server/client)
# =====================================================================
echo "============================================================"
echo "GR00T EVALUATION — S2-S6"
echo "Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

for TASK in S2 S3 S4 S5 S6; do
    CKPT="$GROOT_ROOT/checkpoints/groot_${TASK}_v3"
    SAVE_DIR="$RESULT_ROOT/groot_confounded_${TASK}"

    if [ -f "$SAVE_DIR/overall_summary.json" ]; then
        echo "[$TASK] GR00T results exist, skipping"
        continue
    fi

    if [ ! -d "$CKPT" ]; then
        echo "[$TASK] No GR00T checkpoint at $CKPT, skipping"
        continue
    fi

    echo ""
    echo "[$TASK] Starting GR00T server..."
    source $GROOT_ROOT/.venv/bin/activate
    cd ~/SimplerEnv-OpenVLA
    PYTHONPATH=$GROOT_ROOT:$PYTHONPATH python groot_inference_server.py \
        --checkpoint "$CKPT" --port 9999 &
    SERVER_PID=$!

    echo "[$TASK] Waiting for server (PID $SERVER_PID)..."
    for i in $(seq 1 120); do
        if ss -tlnp | grep -q 9999; then
            echo "[$TASK] Server ready (${i}s)"
            break
        fi
        if ! kill -0 $SERVER_PID 2>/dev/null; then
            echo "[$TASK] ERROR: Server died"
            break
        fi
        sleep 1
    done
    deactivate 2>/dev/null || true

    echo "[$TASK] Running GR00T eval..."
    source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
    conda activate simpler-rawr
    export DISPLAY=""
    python -u eval_groot_simplerenv_v2_tcp.py \
        --checkpoint "$CKPT" \
        --task "$TASK" --condition both --n-episodes $N_EPISODES \
        --save-dir "$SAVE_DIR" \
        --seed $SEED --server-port 9999
    conda deactivate 2>/dev/null || true

    kill $SERVER_PID 2>/dev/null || true
    wait $SERVER_PID 2>/dev/null || true
    echo "[$TASK] GR00T eval done"
done

# =====================================================================
# pi0.5 eval S2-S6 (websocket policy server)
# =====================================================================
echo ""
echo "============================================================"
echo "pi0.5 EVALUATION — S2-S6"
echo "Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

for TASK in S2 S3 S4 S5 S6; do
    CKPT="$OPENPI_ROOT/checkpoints/pi05_google_robot/${TASK}_confounded/9999"
    SAVE_DIR="$RESULT_ROOT/pi05_confounded_${TASK}"

    if [ -f "$SAVE_DIR/overall_summary.json" ]; then
        echo "[$TASK] pi0.5 results exist, skipping"
        continue
    fi

    if [ ! -d "$CKPT" ]; then
        echo "[$TASK] No pi0.5 checkpoint at $CKPT, skipping"
        continue
    fi

    echo ""
    echo "[$TASK] Starting pi0.5 policy server..."
    source $OPENPI_ROOT/.venv/bin/activate
    cd $OPENPI_ROOT
    python scripts/serve_policy.py --port 8000 \
        policy:checkpoint \
        --policy.config pi05_google_robot \
        --policy.dir "$CKPT" &
    SERVER_PID=$!
    cd ~/SimplerEnv-OpenVLA

    echo "[$TASK] Waiting for pi0.5 server..."
    for i in $(seq 1 120); do
        if python3 -c "import socket; s=socket.socket(); s.settimeout(1); s.connect(('localhost', 8000)); s.close()" 2>/dev/null; then
            echo "[$TASK] Server ready (${i}s)"
            break
        fi
        if ! kill -0 $SERVER_PID 2>/dev/null; then
            echo "[$TASK] ERROR: Server died"
            break
        fi
        sleep 1
    done
    deactivate 2>/dev/null || true

    echo "[$TASK] Running pi0.5 eval..."
    source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
    conda activate simpler-rawr
    export DISPLAY=""
    python -u eval_simplerenv.py \
        --model pi05 \
        --task "$TASK" --condition both --n-episodes $N_EPISODES \
        --save-dir "$SAVE_DIR" \
        --seed $SEED \
        --pi05-port 8000
    conda deactivate 2>/dev/null || true

    kill $SERVER_PID 2>/dev/null || true
    wait $SERVER_PID 2>/dev/null || true
    echo "[$TASK] pi0.5 eval done"
done

# =====================================================================
# OpenVLA eval S2 + S4 (S1,S3,S5,S6 already done in results_v2)
# =====================================================================
echo ""
echo "============================================================"
echo "OpenVLA EVALUATION — S2, S4 (new tasks)"
echo "Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
conda activate simpler-rawr
export DISPLAY=""

for TASK in S2 S4; do
    CKPT_DIR=~/SimplerEnv-OpenVLA/output/checkpoints/openvla_${TASK}_confounded+b16+lr-0.0005+lora-r32
    SAVE_DIR="$RESULT_ROOT/openvla_confounded_${TASK}"

    if [ -f "$SAVE_DIR/overall_summary.json" ]; then
        echo "[$TASK] OpenVLA results exist, skipping"
        continue
    fi

    if [ ! -d "$CKPT_DIR" ]; then
        echo "[$TASK] No OpenVLA checkpoint at $CKPT_DIR, skipping"
        continue
    fi

    echo ""
    echo "[$TASK] Running OpenVLA eval..."
    python -u eval_simplerenv.py \
        --model openvla \
        --checkpoint "$CKPT_DIR" \
        --task "$TASK" --condition both --n-episodes $N_EPISODES \
        --save-dir "$SAVE_DIR" \
        --seed $SEED
    echo "[$TASK] OpenVLA eval done"
done

# =====================================================================
# Summary
# =====================================================================
echo ""
echo "============================================================"
echo "ALL EVALS COMPLETE — $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
echo ""

python3 << 'PYEOF'
import json, os

models = {"groot": "results_v3", "pi05": "results_v3", "openvla": "results_v3"}
tasks = ["S1", "S2", "S3", "S4", "S5", "S6"]

# Also check results_v2 for OpenVLA (S1, S3, S5, S6 done there)
openvla_v2 = {"S1": "results_v2/openvla_S1", "S3": "results_v2/openvla_S3",
              "S5": "results_v2/openvla_S5", "S6": "results_v2/openvla_S6"}
groot_v2 = {"S1": "results_v2/groot_confounded_S1"}
pi05_v2 = {"S1": "results_v2/pi05_confounded_S1"}

print(f"{'Task':<6} {'Model':<10} {'BL SR':>8} {'OOD SR':>8} {'Gap':>8}")
print("-" * 45)

base = os.path.expanduser("~/SimplerEnv-OpenVLA/output")

for task in tasks:
    for model in ["groot", "pi05", "openvla"]:
        # Try v3 first, then v2 fallback
        candidates = [f"results_v3/{model}_confounded_{task}"]
        if model == "openvla" and task in openvla_v2:
            candidates.append(openvla_v2[task])
        if model == "groot" and task in groot_v2:
            candidates.append(groot_v2[task])
        if model == "pi05" and task in pi05_v2:
            candidates.append(pi05_v2[task])

        found = False
        for cand in candidates:
            path = os.path.join(base, cand, "overall_summary.json")
            if os.path.exists(path):
                with open(path) as f:
                    data = json.load(f)
                bl = next((s for s in data if s["condition"] == "baseline"), None)
                ood = next((s for s in data if s["condition"] == "ood"), None)
                bl_sr = bl["success_rate"] * 100 if bl else -1
                ood_sr = ood["success_rate"] * 100 if ood else -1
                gap = bl_sr - ood_sr
                print(f"{task:<6} {model:<10} {bl_sr:>7.0f}% {ood_sr:>7.0f}% {gap:>+7.0f}pp")
                found = True
                break
        if not found:
            print(f"{task:<6} {model:<10} {'--':>8} {'--':>8} {'--':>8}")
    print()
PYEOF
