#!/bin/bash
set -e
cd ~/SimplerEnv-OpenVLA
export DISPLAY=""

echo "======================================================"
echo "RAWR FULL PIPELINE: GR00T + pi0.5 on S2-S6"
echo "======================================================"

# ---- PHASE 0: Collect missing demos (S2, S4) ----
echo ""
echo "===== PHASE 0: Demo collection ====="
source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
conda activate simpler-rawr

python3 -u -c "
import sys; sys.path.insert(0, '.')
import json
from collect_scripted_demos import collect_task

with open('simplerenv_tasks.json') as f:
    tasks = json.load(f)

for tid in ['S2', 'S4']:
    print(f'\n=== Collecting {tid} (50 demos) ===', flush=True)
    collect_task(tid, tasks[tid], n_demos=50, save_dir='output/demos_v3', max_attempts=200)
    print(f'{tid} collection complete', flush=True)
"

# Verify all demo counts
echo ""
echo "Demo inventory:"
for TASK in S2 S3 S4 S5 S6; do
    for DIR in output/demos_v3/${TASK}_confounded_demos output/demos_v2/${TASK}_confounded_demos; do
        COUNT=$(ls $DIR/demo_*.npz 2>/dev/null | wc -l)
        if [ $COUNT -gt 0 ]; then
            echo "  $TASK: $COUNT demos ($DIR)"
            break
        fi
    done
done

# ---- PHASE 1: Convert all demos to LeRobot v2 (for GR00T) ----
echo ""
echo "===== PHASE 1a: Convert to LeRobot v2 (GR00T) ====="

declare -A DEMO_PATHS
DEMO_PATHS[S2]="output/demos_v3/S2_confounded_demos"
DEMO_PATHS[S3]="output/demos_v2/S3_confounded_demos"
DEMO_PATHS[S4]="output/demos_v3/S4_confounded_demos"
DEMO_PATHS[S5]="output/demos_v3/S5_confounded_demos"
DEMO_PATHS[S6]="output/demos_v3/S6_confounded_demos"

INSTRUCTIONS_S2="pick up the apple"
INSTRUCTIONS_S3="pick up the can next to the orange"
INSTRUCTIONS_S4="pick up the can between the apple and the blue bottle"
INSTRUCTIONS_S5="move the coke can near the apple"
INSTRUCTIONS_S6="move the sponge near the orange"

for TASK in S2 S3 S4 S5 S6; do
    LEROBOT_DIR=~/.cache/huggingface/lerobot/rawr/simplerenv_${TASK}_confounded
    if [ -d "$LEROBOT_DIR/data" ]; then
        echo ">>> ${TASK}: LeRobot v2 exists"
    else
        INSTR_VAR="INSTRUCTIONS_${TASK}"
        echo ">>> ${TASK}: Converting to LeRobot v2..."
        python convert_npz_to_lerobot_v2.py \
            --demo-dir ${DEMO_PATHS[$TASK]} \
            --output-dir $LEROBOT_DIR \
            --task-description "${!INSTR_VAR}"
    fi
done

# ---- PHASE 1b: Convert for pi0.5 ----
echo ""
echo "===== PHASE 1b: Convert for pi0.5 ====="
conda deactivate 2>/dev/null || true

# Ensure demo symlinks exist for pi0.5 converter (expects demos_v2 path)
for TASK in S2 S4 S5 S6; do
    EXPECTED=~/SimplerEnv-OpenVLA/output/demos_v2/${TASK}_confounded_demos
    ACTUAL=$(realpath ${DEMO_PATHS[$TASK]} 2>/dev/null)
    if [ ! -d "$EXPECTED" ] && [ -d "$ACTUAL" ]; then
        mkdir -p ~/SimplerEnv-OpenVLA/output/demos_v2
        ln -sf $ACTUAL $EXPECTED
        echo "  Symlinked $TASK"
    fi
done

for TASK in S2 S3 S4 S5 S6; do
    REPO_ID="rawr/simplerenv_${TASK}_confounded"
    PI05_DS=~/.cache/huggingface/lerobot/$REPO_ID
    if [ -d "$PI05_DS" ] && [ -f "$PI05_DS/meta/info.json" ]; then
        echo ">>> ${TASK}: pi0.5 dataset exists"
    else
        echo ">>> ${TASK}: Converting for pi0.5..."
        ~/openpi/.venv/bin/python _convert_demos_pi05_pertask.py \
            --task ${TASK} --repo-id $REPO_ID
    fi
done

# Setup pi0.5 norm stats
OPENPI=~/openpi
for TASK in S2 S3 S4 S5 S6; do
    STATS_DIR=$OPENPI/assets/pi05_google_robot/rawr/simplerenv_${TASK}_confounded
    if [ ! -f "$STATS_DIR/norm_stats.json" ]; then
        mkdir -p $STATS_DIR
        cp $OPENPI/assets/pi05_google_robot/simplerenv_google_robot/norm_stats.json $STATS_DIR/
    fi
done
echo "Norm stats ready."

# ---- PHASE 2: GR00T fine-tuning ----
echo ""
echo "===== PHASE 2: GR00T fine-tuning ====="
source ~/Isaac-GR00T/.venv/bin/activate
cd ~/Isaac-GR00T

for TASK in S2 S3 S4 S5 S6; do
    CKPT=~/Isaac-GR00T/checkpoints/groot_${TASK}_v3
    LEROBOT=~/.cache/huggingface/lerobot/rawr/simplerenv_${TASK}_confounded

    if [ -d "$CKPT" ] && ls $CKPT/checkpoint-*/pytorch_model.bin >/dev/null 2>&1; then
        echo ">>> ${TASK}: GR00T checkpoint exists"
    else
        echo ""
        echo ">>> ${TASK}: Fine-tuning GR00T..."
        python scripts/gr00t_finetune.py \
            --dataset-path $LEROBOT \
            --num-epochs 50 \
            --batch-size 32 \
            --output-dir $CKPT \
            --embodiment-tag oxe_google \
            --save-steps 1000 \
            --num-workers 4
        # Copy processor files
        if [ -d "$CKPT/processor" ]; then
            cp $CKPT/processor/*.json $CKPT/ 2>/dev/null || true
        fi
        echo ">>> ${TASK}: GR00T done"
    fi
done

# ---- PHASE 3: pi0.5 fine-tuning ----
echo ""
echo "===== PHASE 3: pi0.5 fine-tuning ====="
deactivate 2>/dev/null || true
source $OPENPI/.venv/bin/activate
cd $OPENPI

for TASK in S2 S3 S4 S5 S6; do
    PI05_CKPT=~/openpi/checkpoints/pi05_google_robot/${TASK}_confounded/9999
    if [ -d "$PI05_CKPT" ]; then
        echo ">>> ${TASK}: pi0.5 checkpoint exists"
    else
        echo ">>> ${TASK}: Fine-tuning pi0.5..."
        XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 WANDB_MODE=disabled \
        python scripts/train.py pi05_google_robot \
            --exp-name ${TASK}_confounded \
            --data.repo-id rawr/simplerenv_${TASK}_confounded \
            --overwrite \
            --batch-size 1 \
            --weight-loader.params-path ~/openpi/checkpoints/pi05_google_robot/params
        echo ">>> ${TASK}: pi0.5 done"
    fi

    # Copy norm stats to checkpoint for serving
    if [ -d "$PI05_CKPT" ]; then
        SERVE_STATS=$PI05_CKPT/assets/rawr/simplerenv_google_robot
        if [ ! -f "$SERVE_STATS/norm_stats.json" ]; then
            mkdir -p $SERVE_STATS
            cp $OPENPI/assets/pi05_google_robot/simplerenv_google_robot/norm_stats.json $SERVE_STATS/
        fi
    fi
done

echo ""
echo "======================================================"
echo "ALL FINE-TUNING COMPLETE"
echo "GR00T + pi0.5 ready for eval on S2-S6"
echo "======================================================"
