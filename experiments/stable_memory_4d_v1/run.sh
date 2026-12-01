#!/usr/bin/env bash
set -eu -o pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=${PERSIST_EGO:-/root/dev/junhee/persist_ego}
export PYTHONPATH="$base/code${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=${PYTHON:-/opt/conda/envs/da3sam3/bin/python}
name=$1
run="$here/output/$name"
src="$base/output/$name"
mkdir -p "$run/viewer"
for x in frames da3 sam_points valid_mask.png; do ln -snf "$src/$x" "$run/$x"; done
for x in meta.json pcd; do ln -snf "$src/viewer/$x" "$run/viewer/$x"; done
"$py" "$here/link.py" "$run"
for tag in stable_write all_write; do
  "$py" "$base/code/eval_sam31.py" --output "$here/output" --name "$name" --tag "$tag" --source merged
  "$py" -c 'from export_inst3d import export_inst3d; import sys; from pathlib import Path; export_inst3d(Path(sys.argv[1]),sys.argv[2])' "$run" "$tag"
  "$py" "$base/code/eval_lift3d.py" --output "$here/output" --name "$name" --tag "$tag"
done
