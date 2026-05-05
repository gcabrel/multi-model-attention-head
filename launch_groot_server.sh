#!/bin/bash
source /home/ubuntu/Isaac-GR00T/.venv/bin/activate
cd /home/ubuntu/SimplerEnv-OpenVLA
export PYTHONPATH=/home/ubuntu/Isaac-GR00T:$PYTHONPATH
python groot_inference_server.py --checkpoint /home/ubuntu/Isaac-GR00T/checkpoints/groot_S1_v2 --port 9999
