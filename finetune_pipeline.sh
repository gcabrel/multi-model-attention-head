#!/bin/bash
set -e
export DISPLAY=""

OPENPI=~/openpi
GROOT_ROOT=~/Isaac-GR00T
BASE_CKPT="$GROOT_ROOT/checkpoints/GR00T-N1.6-3B"
LEROBOT_HOME=~/.cache/huggingface/lerobot

echo "===== GR00T fine-tuning S2-S6 ====="
echo "Started: $(date '+%Y-%m-%d %H:%M:%S')"
source ~/Isaac-GR00T/.venv/bin/activate
cd ~/Isaac-GR00T

for TASK in S2 S3 S4 S5 S6; do
    CKPT=$GROOT_ROOT/checkpoints/groot_${TASK}_v3
    DATASET=$LEROBOT_HOME/rawr/simplerenv_${TASK}_confounded

    if [ -d "$CKPT" ] && ls $CKPT/checkpoint-*/pytorch_model.bin >/dev/null 2>&1; then
        echo ">>> ${TASK}: GR00T checkpoint exists, skipping"
        continue
    fi

    # Clean partial checkpoint
    [ -d "$CKPT" ] && rm -rf "$CKPT"

    echo ""
    echo ">>> ${TASK}: Fine-tuning GR00T... ($(date '+%H:%M:%S'))"

    torchrun --standalone --nproc_per_node=1 --master_port=29500 \
        gr00t/experiment/launch_finetune.py \
        --base_model_path "$BASE_CKPT" \
        --dataset_path "$DATASET" \
        --embodiment_tag OXE_GOOGLE \
        --num_gpus 1 \
        --output_dir "$CKPT" \
        --learning_rate 1e-4 \
        --max_steps 5000 \
        --global_batch_size 8 \
        --gradient_accumulation_steps 8 \
        --warmup_ratio 0.05 \
        --weight_decay 1e-5 \
        --save_steps 1000 \
        --dataloader_num_workers 4

    echo ">>> ${TASK}: GR00T done ($(date '+%H:%M:%S'))"
done

echo ""
echo "===== pi0.5 fine-tuning S2-S6 ====="
deactivate 2>/dev/null || true
source $OPENPI/.venv/bin/activate
cd $OPENPI

for TASK in S2 S3 S4 S5 S6; do
    PI05_CKPT=$OPENPI/checkpoints/pi05_google_robot/${TASK}_confounded/9999
    if [ -d "$PI05_CKPT" ]; then
        echo ">>> ${TASK}: pi0.5 checkpoint exists, skipping"
    else
        echo ""
        echo ">>> ${TASK}: Fine-tuning pi0.5... ($(date '+%H:%M:%S'))"
        XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 WANDB_MODE=disabled \
        python scripts/train.py pi05_google_robot \
            --exp-name ${TASK}_confounded \
            --data.repo-id rawr/simplerenv_${TASK}_confounded \
            --overwrite \
            --batch-size 1 \
            --weight-loader.params-path $OPENPI/checkpoints/pi05_google_robot/params
        echo ">>> ${TASK}: pi0.5 done ($(date '+%H:%M:%S'))"
    fi
    if [ -d "$PI05_CKPT" ]; then
        SERVE_STATS=$PI05_CKPT/assets/rawr/simplerenv_google_robot
        if [ ! -f "$SERVE_STATS/norm_stats.json" ]; then
            mkdir -p $SERVE_STATS
            cp $OPENPI/assets/pi05_google_robot/rawr/simplerenv_google_robot/norm_stats.json $SERVE_STATS/
        fi
    fi
done

echo ""
echo "======================================================"
echo "ALL FINE-TUNING COMPLETE — S2-S6 x GR00T + pi0.5"
echo "$(date '+%Y-%m-%d %H:%M:%S')"
echo "======================================================"
