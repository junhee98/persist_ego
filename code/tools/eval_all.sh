#!/bin/bash
# usage: eval_all.sh <run> <tag>: id metrics (evalq.sh) on <tag> and <tag>_final, moving-object switches, mixed ids, timelines of moved objects
T=$(cd "$(dirname "$0")" && pwd); R=$1; G=$2
source /opt/conda/etc/profile.d/conda.sh; conda activate da3sam3; cd "$T/.."
for X in $G ${G}_final; do [ -d ../output/$R/sam31/$X ] && N=$R bash $T/evalq.sh $X && python $T/switch_kind.py $R $X; done
python $T/mixed_ids.py $R ${G}_final 3 2>&1 | grep -v -i warn
python $T/id_timeline.py $R ${G}_final 2>&1 | grep -v -i warn | cut -c1-260
