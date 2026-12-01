#!/usr/bin/env bash
# One command for the whole study on WSL (after setup and input acquisition):
# prerequisite check -> smoke test (once per code version) -> prepare inputs ->
# teacher sanity gate -> hardware benchmark and configuration lock -> 20
# trainings (resumable) -> evaluation -> analysis, figures, tables -> LaTeX
# paper and PDF with automatic checks. Offline: no network access is made.
#
# Usage: bash scripts/run_all.sh [--fetch] [--skip-smoke] [--dry-run] [--help]
#   --fetch       run the explicit online acquisition step first if inputs are missing
#   --skip-smoke  do not run the smoke test (not recommended on a new machine)
#   --dry-run     print the plan and the steps without running them
# Exit codes: 0 done; 3 paper built but cover metadata missing; 4 study incomplete; other = error.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

FETCH=0; SKIP_SMOKE=0; DRY=0
for a in "$@"; do
  case "$a" in
    --fetch) FETCH=1 ;;
    --skip-smoke) SKIP_SMOKE=1 ;;
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "opção desconhecida: $a" >&2; exit 2 ;;
  esac
done

if [ "$DRY" -eq 1 ]; then
  RUNPY="$PY"; [ -x "$RUNPY" ] || RUNPY="$(command -v python3)"
  echo "Etapas: preflight -> smoke test -> prepare-data -> teacher-check -> benchmark/lock -> init-states ->"
  echo "        20 treinos (retomáveis) -> avaliação -> análise -> figuras/tabelas -> artigo (report/main.pdf)"
  "$RUNPY" -m mo433 plan
  exit 0
fi

need_venv
mkdir -p outputs/logs
if ! "$PY" -m mo433 preflight --require-gpu --require-tex --require-assets; then
  if [ "$FETCH" -eq 1 ]; then
    bash scripts/fetch_assets.sh
    "$PY" -m mo433 preflight --require-gpu --require-tex --require-assets
  else
    echo "Pré-requisitos ausentes (ver FAIL acima). Entradas: bash scripts/fetch_assets.sh (ou coloque os arquivos" >&2
    echo "manualmente, ver README). CUDA/TeX: instale os pré-requisitos do sistema listados em scripts/preflight.sh." >&2
    exit 1
  fi
fi

if [ "$SKIP_SMOKE" -eq 0 ]; then
  current="$(code_hash)"
  if [ -f smoke/SMOKE_PASSED ] && [ "$(cat smoke/SMOKE_PASSED)" = "$current" ]; then
    echo "teste de fumaça já aprovado para esta versão do código; pulando"
  else
    bash scripts/smoke_test.sh
  fi
fi

set +e
"$PY" -m mo433 study 2>&1 | tee -a outputs/logs/run_all.log
rc=${PIPESTATUS[0]}
set -e
case "$rc" in
  0) echo "Concluído. Artigo: report/main.pdf (fonte: report/main.tex)";;
  3) echo "Artigo gerado com campos de capa FALTANDO. Preencha metadata/report_metadata.json e rode: bash scripts/build_report.sh";;
  4) echo "Estudo incompleto: rode o mesmo comando de novo para retomar (bash scripts/run_all.sh)";;
  *) echo "Falhou (código $rc). Veja outputs/logs/ e rode de novo para retomar a partir da última época completa.";;
esac
exit "$rc"
