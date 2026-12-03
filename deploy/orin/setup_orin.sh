#!/bin/bash
# One-time install on a Jetson Orin NX or AGX Orin with JetPack 6.2 (Ubuntu 22.04, Python 3.10). Needs internet. NOT YET RUN ON A JETSON.
set -euo pipefail
cd "$(dirname "$0")"
python3 -c 'import sys; assert sys.version_info[:2] == (3, 10), "expected JetPack 6 with Python 3.10"'
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
# GPU build of torch for Jetson. The plain PyPI torch has no Jetson GPU support. If this address is down, see the NVIDIA Jetson forums for the current one.
pip install torch==2.8.0 torchvision==0.23.0 --index-url "${TORCH_INDEX:-https://pypi.jetson-ai-lab.io/jp6/cu126}"
pip install -r requirements.txt
./fetch_weights.sh
python3 -c 'import torch; assert torch.cuda.is_available(), "torch cannot see the GPU"; print("OK: torch", torch.__version__, torch.cuda.get_device_name(0))'
