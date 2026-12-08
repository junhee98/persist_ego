#!/bin/bash
# usage: dev.sh <tag> [linker args...]: link both dev runs (<seq>_mps, stride 3, 504 px) with the given args, then one line
# per sequence: eval_all metrics + dev_score.py diagnostics (GT, diagnosis only)
T=$(cd "$(dirname "$0")" && pwd); TAG=$1; shift
source /opt/conda/etc/profile.d/conda.sh; conda activate da3sam3; cd $T/..
for q in Apartment_release_decoration_skeleton_seq137 Apartment_release_meal_skeleton_seq136; do
  ( R=${q}_mps
    python assoc_rule4d.py --name $R --src sam_mps --prompts mps --tag $TAG "$@" > ../output/$R/link_$TAG.log 2>&1 || { echo "${q: -6} $TAG FAILED: $(tail -n 1 ../output/$R/link_$TAG.log)"; exit; }
    m=$(bash $T/eval_all.sh $R $TAG 2>&1 | grep -E "^${TAG}_final|mixed share" | sed -E 's/.*recall ([0-9.]+).*gap>100 ([0-9.]+) static ids ([0-9.]+) \| moving ids ([0-9.]+).*labelled ([0-9.]+)/rec \1 gap \2 sid \3 mid \4 mlab \5/; s/.*mixed share ([0-9.]+)/mix \1/' | tr '\n' ' ')
    d=$(python $T/dev_score.py ../output/$R $TAG 2>/dev/null)
    echo "${q: -6} $TAG | $m| $d" ) &
done
wait
