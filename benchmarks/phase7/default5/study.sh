#!/bin/sh
# Run from the repository root on Linux amd64. Only the temporary copy gets
# the strided variant of the existing 4x16 store kernel.
set -eu
work=$(mktemp -d)
git archive 5183432 | tar -x -C "$work"
cp benchmarks/phase7/default5/direct_test.go.txt "$work/direct_test.go"
cd "$work"
sed -n '/^TEXT ·kern4x16StoreAVX(/,/^[[:space:]]*RET$/p' kernel_amd64.s |
  sed 's/kern4x16StoreAVX/directStore/;s/ADDQ \$64, DI/ADDQ R9, DI/' > direct.inc
grep -q 'ADDQ R9, DI' direct.inc
cat direct.inc >> kernel_amd64.s
go test -c -o study
for op in packed direct direct packed packed direct direct packed packed direct direct packed; do
  taskset -c "${CPU:-0}" ./study -test.cpu 1 -test.run '^$' -test.bench "^BenchmarkPointwiseStudy$/./^${op}$" -test.benchtime 200ms
done
