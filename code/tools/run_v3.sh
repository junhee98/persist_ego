#!/bin/bash
# usage: run_v3.sh <seq> <gpu> <run suffix> [run_da3_online args]  -> DA3 -> viewer -> SAM (online feature prompts) -> link -> eval, timed
set -e
source /opt/conda/etc/profile.d/conda.sh; conda activate da3sam3
Q=$1; G=$2; SUF=$3; shift 3
S=$(cd "$(dirname "$0")" && pwd)
R=${Q}_crop_gtpose_$SUF; O=/root/dev/junhee/persist_ego/output
cd /root/dev/junhee/persist_ego/code
n=$(wc -l < $O/${Q}_crop_gtpose/da3/camera_poses.txt)
per() { python -c "print(round($1/$n,3))"; }
SECONDS=0; CUDA_VISIBLE_DEVICES=$G python run_da3_online.py --name ${Q}_crop_gtpose --out $R "$@" > $O/$R.da3.log 2>&1; echo "da3 $(per $SECONDS) s/frame"
cd $O; mv ${Q}_crop_gtpose/$R ./ && mkdir $R/da3 && mv $R/camera_poses.txt $R/results_output $R/run.json $R/da3/
ln -s $O/${Q}_crop_gtpose/frames $R/frames; cp ${Q}_crop_gtpose/valid_mask.png $R/; cp ${Q}_crop_gtpose/da3/chunks.json $R/da3/
cd /root/dev/junhee/persist_ego/code
python eval_depth.py --name $R --step 5 > /dev/null 2>&1; python -c "
import json; d=json.load(open('$O/$R/da3/eval_depth.json')); print('depth d1.05 %.3f d1.10 %.3f scale %.3f jump_p99 %.3f' % (d['delta_1.05'], d['delta_1.10'], d['scale_median'], d['scale_jump_p99']))"
SECONDS=0; python export_viewer.py --name $R > /dev/null 2>&1; echo "viewer (once, not per frame) ${SECONDS}s"
SECONDS=0; CUDA_VISIBLE_DEVICES=$G python sam_points.py --name $R --prompts v3f --tag sam_v3f --dedup 0 --cell 12 --save_emb \
  --online 0.15 --online_feat --lam 0.25 --cand_voxel 0.025 --carve --carve_rel 0.06 --flow_prompts > $O/$R.sam.log 2>&1; echo "sam+prompts $(per $SECONDS) s/frame"
SECONDS=0; python assoc_rule4d.py --name $R --src sam_v3f --prompts v3f --tag lean4f | tail -n 1; echo "link $(per $SECONDS) s/frame"
SECONDS=0; N=$R $S/evalq.sh lean4f; echo "eval ${SECONDS}s"
