#!/bin/bash
# usage: N=<run> evalq.sh <tag> -> one line: id-consistency metrics (no Table 2, no 3D map); uses the GT / viewer caches
set -e
source /opt/conda/etc/profile.d/conda.sh; conda activate da3sam3
cd /root/dev/junhee/persist_ego/code
T=$1
python -c "from export_inst3d import export_inst3d; from pathlib import Path; export_inst3d(Path('../output/$N'), '$T')" > /dev/null
python eval_sam31.py --name $N --tag $T --source merged > /dev/null 2>&1
python eval_lift3d.py --name $N --tag $T > /dev/null 2>&1
python - <<P
import json; d='../output/$N/sam31/$T/'; a=json.load(open(d+'eval_merged.json')); b=json.load(open(d+'eval_lift3d.json'))
print('$T', 'recall %.3f prec %.3f overm %d | gap>100 %.3f static ids %.2f | moving ids %.1f switch %.3f labelled %.2f' % (a['recall@0.5'], a['precision@0.5'], a['overmerged_tracks'], b['same_id_by_gap']['101-10000'], b['static_objects']['distinct_ids'], b['moving_objects']['distinct_ids'], b['moving_objects']['switch_rate'], b['moving_objects']['labelled']))
P
