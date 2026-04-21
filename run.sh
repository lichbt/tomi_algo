#!/bin/bash
set -e
cd "$(dirname "$0")"
echo "== Syntax checks =="
python3 -m py_compile allocation/alloc_engine_v13_memory.py
python3 -m py_compile execution/execution_engine_v2.py
python3 -m py_compile execution/deploy_v2.py

echo "== Dry smoke tests =="
PYTHONPATH=. python3 -c "import allocation.alloc_engine_v13_memory; print('allocator import OK')" || true
PYTHONPATH=. python3 -c "import execution.execution_engine_v2; print('execution import OK')" || true
python3 execution/deploy_v2.py || true

echo "Done"
