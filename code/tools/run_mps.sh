#!/bin/bash
# usage: run_mps.sh <seq> <gpu>: the MPS pipeline (no DA3) on EgoLifter's input (full 1408 px processed frames, valid-pixel
# mask) -> output/<seq>_mps (instances) and output/<seq>_gs_mps (static 3DGS, EgoLifter's loss: render x vignette on valid
# pixels, no depth term). Needs output/<seq>_full (frames, valid_mask.png, da3/camera_poses.txt, da3/chunks.json).
set -e
source /opt/conda/etc/profile.d/conda.sh; conda activate da3sam3
Q=$1; G=$2; R=${Q}_mps; O=/root/dev/junhee/persist_ego/output
cd /root/dev/junhee/persist_ego/code
# 1 depth for SAM: points seen now, mask-free occlusion (3.6 deg), splatted for the prompt visibility test
python mps_depth.py --src ${Q}_full --dst $R --occl 3.6 --splat 5 > $O/$R.depth_sam.log 2>&1
python export_viewer.py --name $R --conf_coef 0 > $O/$R/viewer.log 2>&1
# 2 SAM 3 masks from online 3D prompts on the MPS points
CUDA_VISIBLE_DEVICES=$G python sam_points.py --name $R --prompts mps --tag sam_mps --dedup 0 --cell 12 --save_emb \
  --online 0.15 --online_feat --lam 0.25 --cand_voxel 0.025 --carve --carve_rel 0.06 --flow_prompts --prompt_conf 0 > $O/$R/sam.log 2>&1
# 3 depth for the linker: front-most cluster in each SAM mask
python mps_depth.py --src $R --dst $R --occl 0 --sam sam_mps --splat 1 > $O/$R/depth_link.log 2>&1
python export_viewer.py --name $R --conf_coef 0 > $O/$R/viewer.log 2>&1
# 4 link, evaluate, 4D viewer data
python assoc_rule4d.py --name $R --src sam_mps --prompts mps --tag lean7 > $O/$R/link_lean7.log 2>&1
bash tools/eval_all.sh $R lean7 2>&1 | grep -E "^lean7_final|mixed share"
python export_4d.py --src $R --sam sam_mps --tag lean7_final > $O/$R/export_4d.log 2>&1
# 5 static 3DGS (people and moved objects left out)
CUDA_VISIBLE_DEVICES=$G python ignore_mask.py --name $R > $O/$R/ignore.log 2>&1
CUDA_VISIBLE_DEVICES=$G python gs_refine.py --name $R --tag lean7 --out ${Q}_gs_mps --w_depth 0 > $O/${Q}_gs_mps.log 2>&1
tail -n 30 $O/${Q}_gs_mps.log | grep -i psnr
