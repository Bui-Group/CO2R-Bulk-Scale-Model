#!/usr/bin/env bash
# [workstation] (WSL, a systemd unit): timestamp the COMSOL batch logs of run_sequence.bat as they grow (2026-11-20, the
# solve-time comparison; COMSOL's log has no time per iteration). Every 3 s, for the variant running: when a new "Segregated
# solver iteration N." has started, write the time, N-1 (the iteration just finished), that iteration's "Solution error
# estimates for segregated groups" and the machine's total CPU use (Windows typeperf). Ends after "all done".
L=/mnt/c/Users/[user]/syngas_ref/logs; S=$L/sequence_status.txt
for v in original_rerun refine2_rerun original_tight refine2_tight; do
  out=$L/${v}_stamps.csv; echo "time,finished_iteration,solution_error_estimates,cpu_percent" > "$out"; last=0
  until grep -q "^$v start" "$S" 2>/dev/null; do sleep 3; done
  while ! grep -q "^$v end" "$S" 2>/dev/null; do
    if [ -f "$L/$v.log" ]; then
      n=$(tr -d '\r' < "$L/$v.log" | grep -c '^Segregated solver iteration [0-9]*\.$')
      if [ "$n" -gt "$last" ]; then
        e=$(tr -d '\r' < "$L/$v.log" | grep -A1 '^Solution error estimates for segregated groups' | tail -1)
        cpu=$(/mnt/c/Windows/System32/typeperf.exe "\\Processor(_Total)\\% Processor Time" -sc 1 2>/dev/null | tr -d '\r' | sed -n 3p | cut -d, -f2 | tr -d '"')
        echo "$(date -Is),$((n - 1)),\"$e\",$cpu" >> "$out"; last=$n
      fi
    fi
    sleep 3
  done
  echo "$(date -Is),end,," >> "$out"
done
