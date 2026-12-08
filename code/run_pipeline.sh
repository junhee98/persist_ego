#!/bin/bash
# The whole pipeline on one sequence, step by step (finished steps are skipped). See HANDOFF.md for what each step does.
# usage: run_pipeline.sh <seq> <gpu> <processed dataset dir> [crop|full]
#   crop (default): the centre crop of the processed frames (runs <seq>_crop_*; the results in HANDOFF.md)
#   full          : the full processed frames (runs <seq>_full_*)
# Envs: da3sam3 (most steps), vlm (Qwen3-VL, DINOv3, SigLIP2). Logs: output/<run>.<step>.log
set -u
Q=$1; G=$2; DS=$3; KIND=${4:-crop}; R=${Q}_${KIND}_mpsda3
O=$(cd "$(dirname "$0")/.." && pwd)/output; CODE=$(cd "$(dirname "$0")" && pwd)
P=/opt/conda/envs/da3sam3/bin/python; V=/opt/conda/envs/vlm/bin/python
export CUDA_VISIBLE_DEVICES=$G; cd "$CODE"
step() { echo "[$(date +%H:%M)] $Q ($KIND) $1"; }
L() { echo "$O/$R.$1.log"; }
FULLFLAG=""; [ "$KIND" = full ] && FULLFLAG="--full"

# 1 depth and poses: full frames for the MPS points (if the recording has them), DA3 conditioned on the GT/MPS poses,
#   aligned to the MPS points (scale only)
if ls -d "$DS/../raw/${Q}_M"* > /dev/null 2>&1; then
  step "MPS points";                 [ -d "$O/${Q}_mps/da3/mps_points" ] || { $P prep_run.py --seq $Q --out ${Q}_s3 --stride 3 > "$(L prep)" 2>&1; $P mps_depth.py --src ${Q}_s3 --dst ${Q}_mps --occl 3.6 > "$(L mps)" 2>&1; }
fi
step "DA3 (GT/MPS pose)";            [ -f "$O/${Q}_${KIND}_gtpose/da3/camera_poses.txt" ] || $P run_da3_gt_pose.py --seq $Q --dataset $DS $FULLFLAG > "$(L da3)" 2>&1
step "run (MPS-aligned depth)";      [ -f "$O/$R/da3/run.json" ] || $P tools/make_mpsda3_run.py $Q $FULLFLAG > "$(L make)" 2>&1
# 2 dynamic objects
step "dynamic pixels";               [ -f "$O/$R/dyn/fb2sam/frame_000000.npz" ] || $P dyn_mask.py --name $R --sam --tag fb2sam > "$(L dyn)" 2>&1
step "hands";                        [ -d "$O/$R/hands/hand" ] || $P hand_mask.py --name $R > "$(L hand)" 2>&1
step "dynamic tracks";               [ -f "$O/$R/dyn/trackhand/tracks.json" ] || $P dyn_track.py --name $R --tag trackhand --box_only --hands hand > "$(L trackhand)" 2>&1
step "track names (VLM)";            [ -f "$O/$R/dyn/trackhand/names.json" ] || $V track_names.py --name $R --tag trackhand > "$(L names)" 2>&1
T=objects9; mkdir -p "$O/$R/dyn/$T"
step "hand interactions (VLM)";      [ -f "$O/$R/dyn/$T/interactions.json" ] || $V hand_interact.py --name $R --tag $T > "$(L interact)" 2>&1
step "objects: tracklets";           [ -f "$O/$R/dyn/$T/tracklets.json" ] || $P dyn_text_track.py --stage tracklets --interact --merge_names --persons --name $R --tag $T > "$(L tracklets)" 2>&1
step "objects: embed";               [ -f "$O/$R/dyn/$T/emb.npz" ] || $V tracklet_embed.py --name $R --tag $T > "$(L embed)" 2>&1
step "objects: group";               [ -f "$O/$R/dyn/$T/groups.json" ] || $P dyn_text_track.py --stage group --persons --split --name $R --tag $T > "$(L group)" 2>&1
step "objects: embed gaps";          [ -f "$O/$R/dyn/$T/emb_fill.npz" ] || $V tracklet_embed.py --name $R --tag $T --masks fill_masks.npz --out emb_fill.npz > "$(L embedfill)" 2>&1
step "objects: final";               [ -f "$O/$R/dyn/$T/tracks.json" ] || $P dyn_text_track.py --stage final --persons --split --name $R --tag $T > "$(L final)" 2>&1
$P tools/dyn_video.py $R $T > /dev/null 2>&1
# 3 static linker (lean4)
step "static linker";
if [ ! -d "$O/$R/sam31/lean4_final" ]; then
  FF=""; [ -e "$O/$R/full_frames" ] && FF="--full_frames"   # crop runs: SAM encodes the uncropped frame
  $P export_viewer.py --name $R > "$(L viewer)" 2>&1
  $P sam_points.py --name $R --prompts v3 --tag sam_v3 --dedup 0 --cell 12 --save_emb --online 0.15 --online_feat --lam 0.25 \
     --cand_voxel 0.025 --carve --carve_rel 0.06 $FF > "$(L sam)" 2>&1
  $P assoc_rule4d.py --name $R --src sam_v3 --prompts v3 --tag lean4 > "$(L link)" 2>&1
fi
# 4 scene video: static ids + dynamic objects + people / own body, with kinds
step "scene video";                  [ -f "$O/$R/scene/scene/scene.json" ] || $P merge_scene.py --name $R --dyn $T --tag scene --reach_arm 0.8 > "$(L scene)" 2>&1
$P tools/scene_video.py $R > /dev/null 2>&1
# 5 3DGS: each dynamic object (canonical model + poses), then the whole scene jointly
EG=""; [ -f "$DS/$Q/instances.json" ] && EG="--eval_gt"
step "dynamic object GS"
for i in $($P -c "
import json; d = json.load(open('$O/$R/scene/scene/scene.json'))['ids']
print(' '.join(k for k, v in d.items() if v.get('kind') in ('wearer_object', 'other_object', 'moved_unseen')))"); do
  [ -f "$O/$R/gsdyn/$i/object.npz" ] || $P gs_dyn.py --name $R --id $i $EG >> "$(L gsdyn)" 2>&1
done
step "joint GS";                     [ -f "$O/$R/gs/joint/eval.json" ] || $P gs_joint.py --name $R --out joint > "$(L joint)" 2>&1
# 6 language A: one SigLIP2 embedding per id (ADT: + the category texts and the query evaluation)
step "language A";                   $V lang_ids.py --name $R $([ -n "$EG" ] || echo "--texts object") > "$(L lang)" 2>&1
if [ -n "$EG" ]; then
  step "evaluation (ADT)";           $P gs_table2.py --name $R --model joint 2>&1 | grep "^{"; $P lang_eval.py --name $R 2>&1 | grep "^{"
fi
step "done"
