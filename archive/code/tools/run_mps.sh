#!/bin/bash
# usage: run_mps.sh <seq> <gpu>: the MPS pipeline (no DA3) on EgoLifter's input: every processed RGB frame (full 1408 px,
# valid-pixel mask), worked at 704 px -> output/<seq>_mpsall (instances) and output/<seq>_gs_lift (3DGS of the whole
# sequence + instance features: EgoLifter's lifting reinforced by our ids; static scene = Gaussians not assigned to moved
# ids / people).
set -e
source /opt/conda/etc/profile.d/conda.sh; conda activate da3sam3
export PERSIST_S=704
Q=$1; G=$2; R=${Q}_mpsall; O=/root/dev/junhee/persist_ego/output
cd /root/dev/junhee/persist_ego/code
[ -f $O/${Q}_full1/da3/chunks.json ] || python prep_run.py --seq $Q --out ${Q}_full1 > $O/${Q}_full1.prep.log 2>&1
# 1 depth for SAM: points seen now, mask-free occlusion (3.6 deg), splatted for the prompt visibility test
python mps_depth.py --src ${Q}_full1 --dst $R --occl 3.6 --splat 7 > $O/$R.depth_sam.log 2>&1
python export_viewer.py --name $R --conf_coef 0 > $O/$R/viewer.log 2>&1
# 2 SAM 3 masks from online 3D prompts on the MPS points
CUDA_VISIBLE_DEVICES=$G python sam_points.py --name $R --prompts mps --tag sam_mps --dedup 0 --cell 17 --save_emb \
  --online 0.15 --online_feat --lam 0.25 --cand_voxel 0.025 --carve --carve_rel 0.06 --flow_prompts --prompt_conf 0 > $O/$R/sam.log 2>&1
# 3 depth for the linker: front-most cluster in each SAM mask
python mps_depth.py --src $R --dst $R --occl 0 --sam sam_mps --splat 1 > $O/$R/depth_link.log 2>&1
python export_viewer.py --name $R --conf_coef 0 > $O/$R/viewer.log 2>&1
# 4 link, evaluate, 4D viewer data
python assoc_rule4d.py --name $R --src sam_mps --prompts mps --tag lean9 > $O/$R/link_lean9.log 2>&1
bash tools/eval_all.sh $R lean9 2>&1 | grep -E "^lean9_final|mixed share"
python export_4d.py --src $R --sam sam_mps --tag lean9_final > $O/$R/export_4d.log 2>&1
# 5 people / hands, then the 3DGS with instance features
CUDA_VISIBLE_DEVICES=$G python ignore_mask.py --name $R > $O/$R/ignore.log 2>&1
CUDA_VISIBLE_DEVICES=$G python gs_lift.py --seq $Q --run $R --tag lean9_final --out ${Q}_gs_lift > $O/${Q}_gs_lift.log 2>&1
grep -E '"valid"|assigned' $O/${Q}_gs_lift.log
