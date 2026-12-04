#!/usr/bin/env bash
# Restore the verified Linux environments after cloning the desired branch.
set -Eeuo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
kit=$(cd -- "${1:?usage: bash scripts/workstation_v2/restore_env.sh /path/to/offline-restore}" && pwd -P)
course_python=/opt/dda5001/venv/bin/python3
"$course_python" -c 'import sys, torch; assert sys.version_info[:2] == (3, 12); assert torch.__version__ == "2.9.1+cu130", torch.__version__'
(cd "$kit" && sha256sum -c SHA256SUMS)
cd "$repo"
if [[ ! -x .venv/bin/python ]]; then
  "$course_python" -m venv .venv
fi
course_site=$("$course_python" -c 'import site; print(site.getsitepackages()[0])')
printf '%s\n' "$course_site" > .venv/lib/python3.12/site-packages/c6_course_torch.pth
.venv/bin/python -m pip --disable-pip-version-check install --no-index --no-deps \
  --find-links "$kit/wheels" -r "$repo/data/v2_pilot_20261204/requirements-linux.txt" 'torchvision==0.24.1+cpu'
habitat="$repo/runs/habitat-env-flat"
if [[ ! -x "$habitat/bin/python" ]]; then
  mkdir -p "$habitat"
  tar -xzf "$kit/habitat-linux-x86_64.tar.gz" -C "$habitat"
fi
if [[ -f "$habitat/bin/conda-unpack" && ! -f "$habitat/.c6-restored" ]]; then
  "$habitat/bin/python" "$habitat/bin/conda-unpack"
fi
"$habitat/bin/python" -c 'import habitat_sim; assert habitat_sim.__version__ == "0.3.3"; print("Habitat", habitat_sim.__version__)'
touch "$habitat/.c6-restored"
.venv/bin/python -c 'import torch, torchvision; from transformers import AutoProcessor; print(torch.__version__, torchvision.__version__)'
