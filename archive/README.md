# archive/

Code that is not part of the final pipeline (`code/`, see `HANDOFF.md`): earlier versions and side experiments, kept for
reference. Moved here as is; they import modules from `code/`, so run them with `PYTHONPATH=../../code` (or copy back)
and expect some to need the outputs of their own era.

- `code/`: earlier lifting / linking / moving-object / mapping experiments (assoc3d / assoc4d / assoc_match, map_fuse,
  inst3d_map, object_move, mv_*, track3d, run_da3_online, ...), evaluation of those (eval_3dbox, eval_map, eval_move,
  eval_depth, eval_reid_feats), old viewer exports (gs_export_splat, gs_render_viewer, gs_to_viewer, export_4d), and
  dynamic-mask prototypes (cocluster, dense_masks, maskgraph, sam_cands, egolifter_masks).
- `code/tools/`: development / diagnosis scripts of the linker era (dev*, id_timeline, mixed_ids, switch_kind,
  eval_all.sh, run_v3.sh, run_mps.sh) and of the depth / dynamic-mask studies (depth_compare_export + `viewer/depth.html`,
  dyn_box_video, mask_points_video).
- `code/linker_post_lean5/assoc_rule4d.py`: the static linker after lean5 (commit fd203bd) with later uncommitted
  changes (no merge stage, --many / --tentative options). The final pipeline uses lean4 (commit c538b0a's
  assoc_rule4d.py, in `code/`), which reproduces its results pixel for pixel; lean5 itself is in the git history.
