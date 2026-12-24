#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SCRIPT_DIR}/.env"

if [[ -f "${ENV_FILE}" ]]; then
  while IFS='=' read -r key value; do
    [[ -z "${key}" || "${key}" =~ ^[[:space:]]*# ]] && continue
    key="${key// /}"
    value="${value%$'\r'}"
    value="${value#\"}"
    value="${value%\"}"
    value="${value#\'}"
    value="${value%\'}"
    if [[ "${key}" == "OLLAMA_BASE_URL" || "${key}" == "OLLAMA_MODEL" ]]; then
      export "${key}=${value}"
    fi
  done < "${ENV_FILE}"
fi

OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://127.0.0.1:11434}"
OLLAMA_MODEL="${OLLAMA_MODEL:-qwen2.5:3b}"
if [[ ! "$OLLAMA_BASE_URL" =~ ^https?://(localhost|127\.0\.0\.1)(:[0-9]+)?/?$ ]]; then
  echo "Hãy dùng Ollama cục bộ." >&2
  exit 1
fi
export OLLAMA_NO_CLOUD=1
BG_MODE=false

for arg in "$@"; do
  case "${arg}" in
    --bg) BG_MODE=true ;;
    -h|--help)
      echo "Cách dùng: ./start_ollama.sh [--bg]"
      echo "  Mặc định: khởi động ollama serve, kiểm tra model đã cài theo .env (${OLLAMA_MODEL}) và giữ tiến trình ở foreground."
      echo "  --bg    : chạy ollama serve ở chế độ nền (ghi log vào /tmp/ollama_serve.log)."
      exit 0
      ;;
    *)
      echo "Tham số không hợp lệ: ${arg} (dùng --help để xem hướng dẫn)" >&2
      exit 1
      ;;
  esac
done

if ! command -v ollama >/dev/null 2>&1; then
  echo "Lỗi: Chưa cài đặt 'ollama'. Cài đặt bằng: curl -fsSL https://ollama.com/install.sh | sh" >&2
  exit 1
fi

is_ollama_up() {
  curl --noproxy '*' -fsS "${OLLAMA_BASE_URL}/api/tags" >/dev/null 2>&1
}

ensure_model() {
  if ollama list 2>/dev/null | awk 'NR>1 {print $1}' | grep -Eq "^${OLLAMA_MODEL}(:latest)?$"; then
    echo "Model đã sẵn sàng: ${OLLAMA_MODEL}"
  else
    echo "Chưa có model. Hãy tải trước khi demo bằng ollama pull $OLLAMA_MODEL" >&2
    return 1
  fi
}

if is_ollama_up; then
  echo "Ollama đã chạy sẵn tại ${OLLAMA_BASE_URL}."
  ensure_model
  exit 0
fi

echo "Đang khởi động ollama serve (${OLLAMA_BASE_URL})..."
if [[ "${BG_MODE}" == true ]]; then
  nohup ollama serve >/tmp/ollama_serve.log 2>&1 &
  OLLAMA_PID=$!
else
  ollama serve >/tmp/ollama_serve.log 2>&1 &
  OLLAMA_PID=$!
  trap 'echo ""; echo "Đang dừng ollama serve (PID ${OLLAMA_PID})..."; kill "${OLLAMA_PID}" 2>/dev/null || true' INT TERM
fi

for _ in $(seq 1 30); do
  if is_ollama_up; then
    break
  fi
  sleep 0.5
done

if ! is_ollama_up; then
  echo "Lỗi: Ollama không khởi động được sau 15s. Xem log tại /tmp/ollama_serve.log" >&2
  exit 1
fi

echo "Ollama đã sẵn sàng tại ${OLLAMA_BASE_URL} (PID ${OLLAMA_PID})."
ensure_model

if [[ "${BG_MODE}" == true ]]; then
  echo "Đang chạy nền. Xem log: tail -f /tmp/ollama_serve.log"
else
  echo "Nhấn Ctrl+C để dừng Ollama."
  wait "${OLLAMA_PID}"
fi
