#!/bin/bash
# One-time IndicF5 setup. Run on the LOGIN node (the GPU node has no internet).
#
# Before running:
#   1. In a browser, open https://huggingface.co/ai4bharat/IndicF5 and accept its terms (the model is gated).
#   2. On the login node:  source /apps/anaconda3/bin/activate my_ultravox && huggingface-cli login
#      (paste a READ token from https://huggingface.co/settings/tokens; it is stored in ~/.cache/huggingface/token)
#
# What it does:
#   - makes a small venv layered on my_ultravox (--system-site-packages), so my_ultravox itself is untouched;
#     torch / torchaudio / transformers / numpy are pinned to my_ultravox's versions so nothing is swapped
#   - installs the f5_tts package from the IndicF5 GitHub repo into that venv
#   - downloads ai4bharat/IndicF5 and the vocoder charactr/vocos-mel-24khz into the normal HF cache,
#     so the GPU job can load them with HF_HUB_OFFLINE=1
set -euo pipefail
source /apps/anaconda3/bin/activate my_ultravox
cd "${PBS_O_WORKDIR:-$HOME/indic_ultravox}"
VENV=envs/indicf5

if [ ! -x "$VENV/bin/python" ]; then
  python -m venv --system-site-packages "$VENV"
fi
"$VENV/bin/python" - <<'EOF' > /tmp/indicf5_constraints_$USER.txt
import importlib.metadata as m
for p in ["torch", "torchaudio", "transformers", "numpy", "datasets", "accelerate", "huggingface_hub", "tokenizers", "safetensors"]:
    try:
        print(f"{p}=={m.version(p)}")
    except m.PackageNotFoundError:
        pass
EOF
echo "pinned:"; cat /tmp/indicf5_constraints_$USER.txt
"$VENV/bin/pip" install --quiet -c /tmp/indicf5_constraints_$USER.txt "git+https://github.com/ai4bharat/IndicF5.git"
"$VENV/bin/python" -c "import f5_tts, vocos, x_transformers, torch, transformers; print('imports ok | torch', torch.__version__, '| transformers', transformers.__version__)"

"$VENV/bin/python" - <<'EOF'
from huggingface_hub import snapshot_download
for repo in ["charactr/vocos-mel-24khz", "ai4bharat/IndicF5"]:
    p = snapshot_download(repo)
    print("downloaded", repo, "->", p)
EOF
echo "IndicF5 setup done. Disk:"; du -sh "$VENV" ~/.cache/huggingface/hub/models--ai4bharat--IndicF5 ~/.cache/huggingface/hub/models--charactr--vocos-mel-24khz 2>/dev/null || true
