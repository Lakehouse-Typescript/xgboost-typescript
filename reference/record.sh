#!/bin/bash
# Records cases with the real XGBoost and carries on when the library aborts.
# Usage: record.sh PYTHON GENERATOR SEED COUNT OUT [options of the generator]
here=$(cd "$(dirname "$0")" && pwd)
python=$1 generator=$2 seed=$3 count=$4 out=$5
shift 5
start=0
: > "$out"
while [ "$start" -lt "$count" ]; do
  LD_PRELOAD=$here/math/math.so "$python" -W ignore "$here/$generator" "$seed" "$count" --start "$start" "$@" >> "$out" 2> "$out.log"
  status=$?
  [ $status = 0 ] && break
  last=$(grep -a '^CASE' "$out.log" | tail -1 | cut -d' ' -f2)
  # Only signals come from the library. Anything else is a mistake in the generator.
  if [ $status -lt 128 ] || [ -z "$last" ]; then cat "$out.log" >&2; exit 1; fi
  start=$((last + 1))
done
rm -f "$out.log"
