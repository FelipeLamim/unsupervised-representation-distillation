#!/usr/bin/env bash
# Offline end-to-end smoke test with synthetic data and a random test teacher.
# Runs the unit tests and the production entry points on tiny inputs under
# smoke/ (never under outputs/), including an interrupted-and-resumed run and
# the refusal of the strict final report. Takes a few minutes; uses the GPU if
# present, otherwise the CPU (allowed only for this tiny synthetic test).
# Usage: bash scripts/smoke_test.sh [--keep]
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv
CFG=(--config configs/smoke.json)
SMOKE="$PROJECT_ROOT/smoke"

if [ "${1:-}" != "--keep" ] && [ -d "$SMOKE" ]; then
  if [ -f "$SMOKE/.mo433_smoke_dir" ]; then
    rm -rf -- "$SMOKE"
  else
    echo "ERRO: $SMOKE existe mas não foi criado pelo teste de fumaça; remova-o manualmente" >&2
    exit 1
  fi
fi
mkdir -p "$SMOKE"
touch "$SMOKE/.mo433_smoke_dir"
real_before="$(find outputs -type f 2>/dev/null | wc -l || true)"

echo "== 1/8 testes unitários"
"$PY" -m unittest discover -s tests -t . 2>&1 | tee "$SMOKE/unit_tests.log"

echo "== 2/8 entradas sintéticas (imagens no formato STL-10 + professor aleatório)"
"$PY" -m mo433 "${CFG[@]}" smoke-setup
echo "== 3/8 dados e divisões"
"$PY" -m mo433 "${CFG[@]}" prepare-data --allow-cpu
echo "== 4/8 verificação do professor"
"$PY" -m mo433 "${CFG[@]}" teacher-check --allow-cpu
echo "== 5/8 benchmark e trava da configuração"
"$PY" -m mo433 "${CFG[@]}" benchmark --allow-cpu
"$PY" -m mo433 "${CFG[@]}" init-states --allow-cpu
echo "== 6/8 interrupção simulada (1 época) e retomada pelo estudo completo"
"$PY" -m mo433 "${CFG[@]}" train --run-id half_small_B_s17 --stop-after-epochs 1 --allow-cpu
"$PY" -m mo433 "${CFG[@]}" study --allow-cpu
"$PY" -m mo433 "${CFG[@]}" verify
echo "== 7/8 o relatório final estrito deve recusar saídas sintéticas"
set +e
"$PY" -m mo433 "${CFG[@]}" report --mode final >"$SMOKE/final_refusal.log" 2>&1
rc=$?
set -e
if [ "$rc" -eq 0 ]; then
  echo "FALHA: o alvo final aceitou saídas sintéticas" >&2
  exit 1
fi
echo "recusa confirmada (código $rc)"
echo "== 8/8 isolamento"
real_after="$(find outputs -type f 2>/dev/null | wc -l || true)"
if [ "$real_before" != "$real_after" ]; then
  echo "FALHA: o teste de fumaça alterou outputs/" >&2
  exit 1
fi
code_hash > "$SMOKE/SMOKE_PASSED"
echo "SMOKE OK (relatório sintético em smoke/report/; nada disso entra no artigo)"
