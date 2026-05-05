#!/bin/bash
set -e
cd ~/SimplerEnv-OpenVLA
export DISPLAY=""
OPENPI=~/openpi

# Step 1: Fix the pi0.5 converter script (syntax error in try/except)
cat > /tmp/fix_converter.py << 'PYFIX'
import re
path = "/home/ubuntu/SimplerEnv-OpenVLA/_convert_demos_pi05_pertask.py"
with open(path) as f:
    content = f.read()
# Fix the double try/except
content = content.replace(
    "    try:\n        try:\n        dataset.consolidate()\n    except AttributeError:\n        pass  # old lerobot API\n    except AttributeError:\n        pass",
    "    try:\n        dataset.consolidate()\n    except AttributeError:\n        pass"
)
with open(path, "w") as f:
    f.write(content)
print("Fixed converter syntax")
PYFIX
python3 /tmp/fix_converter.py

# Step 2: Convert S2-S6 for pi0.5 using SEPARATE repo_ids
echo ""
echo "===== Converting demos for pi0.5 ====="
source $OPENPI/.venv/bin/activate

for TASK in S2 S3 S4 S5 S6; do
    REPO_ID="rawr/pi05_simplerenv_${TASK}_confounded"
    PI05_DS=~/.cache/huggingface/lerobot/$REPO_ID
    if [ -d "$PI05_DS" ] && [ -f "$PI05_DS/meta/info.json" ]; then
        echo ">>> ${TASK}: pi0.5 dataset exists at $REPO_ID"
    else
        echo ">>> ${TASK}: Converting for pi0.5..."
        python _convert_demos_pi05_pertask.py \
            --task ${TASK} --repo-id $REPO_ID
    fi
done

# Step 3: Set up norm stats
echo ""
echo "===== Setting up norm stats ====="
for TASK in S2 S3 S4 S5 S6; do
    STATS=$OPENPI/assets/pi05_google_robot/rawr/pi05_simplerenv_${TASK}_confounded
    if [ ! -f "$STATS/norm_stats.json" ]; then
        mkdir -p $STATS
        cp $OPENPI/assets/pi05_google_robot/rawr/simplerenv_google_robot/norm_stats.json $STATS/
        echo "  ${TASK}: norm stats copied"
    fi
done

# Step 4: Fine-tune pi0.5
echo ""
echo "===== pi0.5 fine-tuning S2-S6 ====="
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
            --data.repo-id rawr/pi05_simplerenv_${TASK}_confounded \
            --overwrite \
            --batch-size 1 \
            --weight-loader.params-path $OPENPI/checkpoints/pi05_google_robot/params
        echo ">>> ${TASK}: pi0.5 done ($(date '+%H:%M:%S'))"
    fi
    # Copy norm stats to checkpoint for serving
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
echo "pi0.5 FINE-TUNING COMPLETE — $(date '+%Y-%m-%d %H:%M:%S')"
echo "======================================================"
