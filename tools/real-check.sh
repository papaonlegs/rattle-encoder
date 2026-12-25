#!/bin/bash
# The author's own helper, for a throwaway Linux machine: it installs PyTorch and transformers into /tmp/ref-venv,
# fetches the published models into /tmp/ref-work and runs tools/real_check.py.
# It needs Python 3 with venv (or sudo and apt-get), the network, about 3 GB of disk, and out/cases and out/convert,
# which ./build.sh leaves there. From the repository's folder:
#   ./build.sh && bash tools/real-check.sh
set -e
grep -m1 "model name" /proc/cpuinfo; nproc
python3 -m venv /tmp/ref-venv >/dev/null 2>&1 || { sudo apt-get update -qq >/dev/null 2>&1; sudo apt-get install -y -qq python3-venv >/dev/null 2>&1; python3 -m venv /tmp/ref-venv; }
/tmp/ref-venv/bin/pip -q install --index-url https://download.pytorch.org/whl/cpu torch 2>&1 | tail -2
/tmp/ref-venv/bin/pip -q install transformers huggingface_hub safetensors numpy 2>&1 | tail -2
chmod +x out/cases out/convert
mkdir /tmp/ref-work
HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error /tmp/ref-venv/bin/python -I tools/real_check.py out /tmp/ref-work 2>&1 | grep -v "Warning\|warn"
