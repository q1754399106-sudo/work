#!/bin/bash
# PLAN_STAGE4H_ZH.md: fld_run_h then fld_eval_h, one MATLAB process, resumable; retried after a failure
# (10 min wait, up to 12 tries). Log: logs/stage4h.log
cd "$(dirname "$0")"; L=../logs/stage4h.log
for try in $(seq 1 12); do
  [ -f ../cache/fld45/images.mat ] && break
  echo "=== fld_run_h try $try $(date '+%F %T') ===" >> $L
  matlab -batch "fld_run_h('fld45')" >> $L 2>&1 || sleep 600
done
[ -f ../cache/fld45/images.mat ] || { echo "GAVE UP" >> $L; exit 1; }
matlab -batch "fld_eval_h('fld45')" >> $L 2>&1
echo "=== stage 4h done $(date '+%F %T') ===" >> $L
