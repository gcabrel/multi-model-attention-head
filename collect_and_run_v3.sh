#!/bin/bash
set -e
source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
conda activate simpler-rawr
cd ~/SimplerEnv-OpenVLA
export DISPLAY=""

echo "============================================"
echo "RAWR v3: Collecting S3v2 + S6v2 demos"
echo "============================================"

# Collect 50 demos for S3 and S6 (new configs)
python3 -u -c "
import sys; sys.path.insert(0, '.')
import json
from collect_scripted_demos import collect_task

with open('simplerenv_tasks.json') as f:
    tasks = json.load(f)

for tid in ['S3', 'S5', 'S6']:
    print(f'\n=== Collecting {tid} (50 demos) ===', flush=True)
    collect_task(tid, tasks[tid], n_demos=50, save_dir='output/demos_v3', max_attempts=200)
    print(f'{tid} collection complete', flush=True)
"

echo ""
echo "Demo collection done. Checking counts:"
for d in S3 S5 S6; do
    echo "$d: $(ls output/demos_v3/${d}_confounded_demos/demo_*.npz 2>/dev/null | wc -l) demos"
done

echo ""
echo "============================================"
echo "Phase 2: OpenVLA fine-tuning S3v2 + S6v2"
echo "============================================"

# S5 already has demos from v2, reuse those
# Fine-tune OpenVLA on S3, S5, S6

BATCH_SIZE=16
LORA_RANK=32
LR="0.0005"
N_EPOCHS=20
SAVE_STEPS=500

for TASK in S3 S5 S6; do
    DEMO_DIR="output/demos_v3/${TASK}_confounded_demos"
    CHECKPOINT="output/checkpoints_v3/openvla_${TASK}_confounded+b${BATCH_SIZE}+lr-${LR}+lora-r${LORA_RANK}"

    if [ -f "${CHECKPOINT}/config.json" ]; then
        echo ">>> ${TASK}: Checkpoint exists, skipping"
    else
        echo ""
        echo ">>> ${TASK}: Starting fine-tuning..."
        torchrun --standalone --nnodes 1 --nproc-per-node 1 finetune_npz.py \
            --task ${TASK} \
            --demo_dir ${DEMO_DIR} \
            --run_root_dir output/checkpoints_v3 \
            --batch_size ${BATCH_SIZE} \
            --lora_rank ${LORA_RANK} \
            --learning_rate ${LR} \
            --n_epochs ${N_EPOCHS} \
            --save_steps ${SAVE_STEPS}
        echo ">>> ${TASK}: Fine-tuning complete"
    fi
done


echo ""
echo "============================================"
echo "Phase 3: OpenVLA eval S3, S5, S6"
echo "============================================"

N_EVAL=50
for TASK in S3 S5 S6; do
    CHECKPOINT="output/checkpoints_v3/openvla_${TASK}_confounded+b${BATCH_SIZE}+lr-${LR}+lora-r${LORA_RANK}"
    UNNORM_KEY="${TASK}_confounded"
    SAVE_DIR="output/results_v3/openvla_${TASK}"

    if [ -f "${SAVE_DIR}/${TASK}_baseline/summary.json" ] && [ -f "${SAVE_DIR}/${TASK}_ood/summary.json" ]; then
        echo ">>> ${TASK}: Results exist, skipping"
    else
        echo ""
        echo ">>> ${TASK}: Evaluating..."
        python -u eval_simplerenv.py \
            --model openvla \
            --checkpoint ${CHECKPOINT} \
            --unnorm-key ${UNNORM_KEY} \
            --task ${TASK} \
            --condition both \
            --n-episodes ${N_EVAL} \
            --save-dir ${SAVE_DIR} \
            --seed 42
        echo ">>> ${TASK}: Eval complete"
    fi
done

echo ""
echo "============================================"
echo "RESULTS SUMMARY"
echo "============================================"
for TASK in S3 S5 S6; do
    SAVE_DIR="output/results_v3/openvla_${TASK}"
    BL="${SAVE_DIR}/${TASK}_baseline/summary.json"
    OOD="${SAVE_DIR}/${TASK}_ood/summary.json"
    if [ -f "$BL" ] && [ -f "$OOD" ]; then
        python3 -c "
import json
bl = json.load(open('$BL'))
ood = json.load(open('$OOD'))
gap = bl['success_rate']*100 - ood['success_rate']*100
print(f'${TASK}  BL={bl["success_rate"]*100:.0f}%  OOD={ood["success_rate"]*100:.0f}%  gap={gap:+.0f}pp')
"
    else
        echo "${TASK}: (no results yet)"
    fi
done

echo ""
echo "Pipeline v3 complete!"
