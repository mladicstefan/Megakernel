#!/usr/bin/env bash
# What a compiled megakernel costs, with no GPU and no ptxas rerun: registers, stack (spills),
# static shared memory, SASS instruction count and the load/store opcodes, for one or two
# megakernel.cu.o objects. Give the base first and diff the two blocks it prints.
#   sizes.sh <base megakernel.cu.o> [candidate megakernel.cu.o]
# The count is verify.sh gate's (same awk), so it matches gate.sm_89.sass.
set -euo pipefail
CUDA_BIN=${CUDA_BIN:-/opt/cuda/bin}
[[ $# -ge 1 ]] || { sed -n '2,7p' "$0"; exit 2; }
one() {
    local obj=$1 tmp
    tmp=$(mktemp)
    "$CUDA_BIN/cuobjdump" -sass -arch sm_89 "$obj" |
        awk '/Function :/ { k = /megakernel/ } k && /^ +\/\*[0-9a-f]{4,}\*\/ +[^ \/].*;/' >"$tmp"
    "$CUDA_BIN/cuobjdump" --dump-resource-usage "$obj" | grep -A1 'Function .*megakernel' | grep REG |
        sed 's/^ *//; s/ CONSTANT.*//'
    echo "sass     $(wc -l <"$tmp") instructions"
    grep -oE '\b(LDG|LD|STG|ST|LDS|STS|LDL|STL)(\.[A-Z0-9_]+)*' "$tmp" | sort | uniq -c | sort -rn | head -10 |
        awk '{ printf "  %5d %s\n", $1, $2 }'
    rm -f "$tmp"
}
for obj in "$@"; do
    echo "== $obj"
    one "$obj"
done
