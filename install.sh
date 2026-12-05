#!/usr/bin/env bash
# ==============================================================================
# PaperCraft Diorama · 一键环境安装脚本 (One-Click Installer)
#
# 用法 / Usage:
#   ./install.sh                    # 自动检测硬件（有 NVIDIA GPU 装 GPU 栈，否则装轻量 CPU 栈）
#   ./install.sh --cpu              # 强制安装轻量 CPU (lite) 模式依赖（零模型权重、极速启动）
#   ./install.sh --gpu              # 强制安装完整 CUDA GPU 模式依赖
#   ./install.sh --torch-cpu        # 在 CPU 模式下额外安装 CPU 版 PyTorch
#   ./install.sh --download-models  # 安装完成后自动下载开源视觉权重 (~2-3 GB)
#   ./install.sh --reinstall        # 重新创建 .venv 与 frontend/node_modules
#   ./install.sh --start            # 安装并自检完成后直接启动前后端开发服务
# ==============================================================================
set -euo pipefail
unset PYTHONPATH

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

MODE="auto"
WITH_TORCH_CPU=0
DOWNLOAD_MODELS=0
START_SERVERS=0
SKIP_TESTS=0
REINSTALL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu|--lite)
      MODE="cpu"
      shift
      ;;
    --gpu|--cuda)
      MODE="gpu"
      shift
      ;;
    --torch-cpu)
      WITH_TORCH_CPU=1
      shift
      ;;
    --download-models|--with-models)
      DOWNLOAD_MODELS=1
      shift
      ;;
    --reinstall|--clean)
      REINSTALL=1
      shift
      ;;
    --start|--run)
      START_SERVERS=1
      shift
      ;;
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    -h|--help)
      sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "[ERROR] 未知参数: $1 (使用 --help 查看说明)" >&2
      exit 1
      ;;
  esac
done

log()  { printf "\033[1;34m[PaperCraft]\033[0m %s\n" "$*"; }
ok()   { printf "\033[1;32m[  OK  ]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[ WARN ]\033[0m %s\n" "$*"; }
err()  { printf "\033[1;31m[ERROR ]\033[0m %s\n" "$*" >&2; }

# 1. 检查基础运行环境 (Python >= 3.10, Node.js >= 18，推荐 >= 20)
if ! command -v python3 >/dev/null 2>&1; then
  err "未检测到 python3，请先安装 Python 3.10 或更高版本。"
  exit 1
fi

PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
PY_OK="$(python3 -c 'import sys; print(int(sys.version_info >= (3, 10)))')"
if [[ "$PY_OK" != "1" ]]; then
  err "当前 Python 版本为 ${PY_VER}，需要 Python >= 3.10。"
  exit 1
fi
ok "检测到 Python ${PY_VER}"

if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  err "未检测到 node 或 npm，请先安装 Node.js >= 20（最低 >= 18）。"
  exit 1
fi
NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]')"
NPM_EXTRA_FLAGS=()
if [[ "$NODE_MAJOR" -lt 18 ]]; then
  err "当前 Node.js 版本为 $(node -v)，需要 Node.js >= 18（推荐 >= 20）。"
  exit 1
elif [[ "$NODE_MAJOR" -lt 20 ]]; then
  warn "检测到 Node $(node -v)（推荐 Node >= 20）；将启用 --force 以确保 Tailwind v4 原生可选绑定完整安装"
  NPM_EXTRA_FLAGS+=(--force)
else
  ok "检测到 Node $(node -v) / npm $(npm -v)"
fi

# 2. 自动识别 CPU / GPU 模式
if [[ "$MODE" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    MODE="gpu"
    ok "检测到 NVIDIA GPU，将按 GPU 完整模式安装依赖"
  else
    MODE="cpu"
    log "未检测到可用 NVIDIA GPU，将按轻量 CPU (lite) 模式安装依赖"
  fi
else
  log "已指定安装模式: ${MODE}"
fi

# 3. 创建并升级 Python 虚拟环境 (.venv)
VENV_DIR="${VENV_DIR:-${ROOT_DIR}/.venv}"
if [[ "$REINSTALL" == "1" ]]; then
  rm -rf "$VENV_DIR" "${ROOT_DIR}/frontend/node_modules"
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  rm -rf "$VENV_DIR"
  log "正在创建 Python 虚拟环境 (.venv)..."
  if ! python3 -m venv "$VENV_DIR" >/dev/null 2>&1; then
    rm -rf "$VENV_DIR"
    warn "系统缺少 ensurepip (python3-venv)，自动切换 virtualenv 创建虚拟环境..."
    if ! python3 -m virtualenv --version >/dev/null 2>&1; then
      python3 -m pip install --no-cache-dir --user --quiet virtualenv || python3 -m pip install --no-cache-dir --break-system-packages --user --quiet virtualenv
    fi
    python3 -m virtualenv "$VENV_DIR"
  fi
fi

VENV_PY="${VENV_DIR}/bin/python"

log "正在升级 pip / wheel..."
"$VENV_PY" -m pip install --no-cache-dir --upgrade pip wheel >/dev/null

# 4. 安装 Python 依赖
log "正在安装后端核心与视觉算法依赖 (requirements.txt)..."
"$VENV_PY" -m pip install --no-cache-dir -r "${ROOT_DIR}/requirements.txt"

if [[ "$MODE" == "gpu" ]]; then
  log "正在安装 CUDA 版 PyTorch 与 GPU 深度视觉模型栈 (requirements-gpu.txt)..."
  "$VENV_PY" -m pip install --no-cache-dir torch torchvision
  "$VENV_PY" -m pip install --no-cache-dir -r "${ROOT_DIR}/requirements-gpu.txt"
elif [[ "$WITH_TORCH_CPU" == "1" ]]; then
  log "正在安装轻量 CPU 版 PyTorch..."
  "$VENV_PY" -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi
ok "Python 依赖安装完成"

# 5. 安装前端依赖
log "正在检查/安装前端依赖 (frontend/)..."
if [[ "$REINSTALL" == "0" && -x "${ROOT_DIR}/frontend/node_modules/.bin/vite" && -x "${ROOT_DIR}/frontend/node_modules/.bin/tsc" ]]; then
  ok "检测到已有前端依赖 (frontend/node_modules)，跳过重复安装（如需重装可加 --reinstall）"
elif [[ -f "${ROOT_DIR}/frontend/package-lock.json" ]]; then
  npm --prefix "${ROOT_DIR}/frontend" ci --no-audit --no-fund "${NPM_EXTRA_FLAGS[@]}" || npm --prefix "${ROOT_DIR}/frontend" install --no-audit --no-fund "${NPM_EXTRA_FLAGS[@]}"
  ok "前端依赖安装完成"
else
  npm --prefix "${ROOT_DIR}/frontend" install --no-audit --no-fund "${NPM_EXTRA_FLAGS[@]}"
  ok "前端依赖安装完成"
fi

# 6. 初始化 .env 配置文件与数据目录
mkdir -p "${ROOT_DIR}/data/bundles" "${ROOT_DIR}/data/uploads"
if [[ ! -f "${ROOT_DIR}/.env" ]]; then
  cp "${ROOT_DIR}/.env.example" "${ROOT_DIR}/.env"
  if [[ "$MODE" == "gpu" ]]; then
    python3 - << 'PYEOF'
from pathlib import Path
p = Path(".env")
txt = p.read_text(encoding="utf-8")
p.write_text(txt.replace("CV_ENGINE=lite", "CV_ENGINE=gpu", 1), encoding="utf-8")
PYEOF
  fi
  ok "已从 .env.example 生成默认 .env (CV_ENGINE=${MODE/cpu/lite})"
else
  log "检测到已有 .env 文件，保留现有配置"
fi

# 7. 按需下载 GPU 视觉模型权重
if [[ "$DOWNLOAD_MODELS" == "1" ]]; then
  log "正在检查并下载开源视觉模型权重 (./weights/)..."
  "$VENV_PY" "${ROOT_DIR}/scripts/download_models.py"
  ok "模型权重准备就绪"
elif [[ "$MODE" == "gpu" ]]; then
  warn "当前未自动下载 GPU 模型权重；如需启用完整 GPU 管线，请运行: make download-models"
fi

# 8. 快速自检（前端类型检查 + 核心契约测试）
if [[ "$SKIP_TESTS" == "0" ]]; then
  log "正在执行安装后快速自检..."
  PYTHONPATH="$ROOT_DIR" "$VENV_PY" -m pytest "${ROOT_DIR}/tests/test_wave0_contracts.py" -q
  npm --prefix "${ROOT_DIR}/frontend" run typecheck
  ok "前后端快速自检通过！"
fi

echo ""
ok "🎉 PaperCraft Diorama 环境安装全部完成！"
echo "  - 一键启动前后端开发服务 : make dev"
echo "  - 单独启动后端 API       : .venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000"
echo "  - 单独启动前端页面       : npm --prefix frontend run dev -- --host 0.0.0.0 --port 5173"
if [[ "$MODE" == "gpu" && "$DOWNLOAD_MODELS" == "0" ]]; then
  echo "  - 下载 GPU 开源模型权重  : make download-models"
fi
echo ""

if [[ "$START_SERVERS" == "1" ]]; then
  exec make dev
fi
