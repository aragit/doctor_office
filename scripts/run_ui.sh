#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/mobius/doctor_office"
OLLAMA_HOST="${OLLAMA_HOST:-http://127.0.0.1:11434}"
MODEL_NAME="${OLLAMA_MODEL:-qwen2.5:1.5b}"
KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-30m}"
STREAMLIT_ADDR="${STREAMLIT_SERVER_ADDRESS:-127.0.0.1}"
STREAMLIT_PORT="${STREAMLIT_SERVER_PORT:-8501}"

export LLM_TIMEOUT_SECONDS="${LLM_TIMEOUT_SECONDS:-300}"

cd "$PROJECT_DIR"

# 1. Start ollama serve only if Ollama is not already listening
if curl -sf "${OLLAMA_HOST}/api/tags" > /dev/null 2>&1; then
  echo "[ollama] Already running at ${OLLAMA_HOST}"
else
  echo "[ollama] Starting ollama serve in background..."
  nohup ollama serve > /tmp/ollama_serve.log 2>&1 &
  for _ in $(seq 1 30); do
    if curl -sf "${OLLAMA_HOST}/api/tags" > /dev/null 2>&1; then
      echo "[ollama] Ready at ${OLLAMA_HOST}"
      break
    fi
    sleep 1
  done
fi

# 2. Pre-warm the model before launching Streamlit
echo "[warmup] Warming up ${MODEL_NAME} (keep_alive=${KEEP_ALIVE})..."
curl -sf "${OLLAMA_HOST}/api/generate" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"${MODEL_NAME}\",
    \"prompt\": \"ok\",
    \"keep_alive\": \"${KEEP_ALIVE}\",
    \"options\": {\"num_predict\": 1}
  }" > /dev/null

ollama ps || true

# 3. Activate virtual environment and start Streamlit
if [ -f "$PROJECT_DIR/venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$PROJECT_DIR/venv/bin/activate"
fi

export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

echo "[streamlit] Launching on http://${STREAMLIT_ADDR}:${STREAMLIT_PORT}"
exec streamlit run app/streamlit_app.py \
  --server.address "$STREAMLIT_ADDR" \
  --server.port "$STREAMLIT_PORT"
