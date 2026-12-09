#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
npm run test:native
python3 scripts/test-service.py
python3 scripts/test-topk.py
clang++ -std=c++17 -O1 -g -fsanitize=address,undefined native/test-cpu.cpp -o native/test-cpu
./native/test-cpu
clang++ -std=c++17 -O1 -g -fsanitize=address,undefined native/test-topk.cpp -o native/test-topk
./native/test-topk
npm run typecheck
npm test
npm run build
