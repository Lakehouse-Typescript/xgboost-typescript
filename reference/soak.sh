#!/bin/bash
# Records and compares many seeds in parallel. Keeps the cases of seeds with differences.
# Usage: soak.sh PYTHON GENERATOR FIRST_SEED LAST_SEED COUNT FOLDER [options of the generator]
# THREADS=N repeats every comparison with N threads.
set -u
export here=$(cd "$(dirname "$0")" && pwd) python=$1 generator=$2 count=$5 folder=$6
first=$3 last=$4
shift 6
export options="$*"
mkdir -p "$folder"
one() {
  file=$folder/${generator%.py}-$1.jsonl
  "$here/record.sh" "$python" "$generator" "$1" "$count" "$file" $options 2> /dev/null
  local ok=1
  for n in 1 ${THREADS:-}; do
    node --max-old-space-size=3000 "$here/compare.ts" --threads "$n" "$file" > "$file.$n.txt" 2>&1 || ok=0
    echo "seed $1, threads $n: $(tail -n 1 "$file.$n.txt")"
  done
  if [ $ok = 1 ]; then rm "$file"; fi
}
export -f one
seq "$first" "$last" | xargs -P "$(nproc)" -I{} bash -c 'one {}'
