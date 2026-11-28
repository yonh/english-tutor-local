#!/bin/bash
# 一键启动离线英语对聊服务
cd "$(dirname "$0")"

# 选择兼容的 Python（kokoro-onnx 要求 3.10~3.13，不支持 3.14+）
PYBIN=""
for p in python3.13 python3.12 python3.11 python3.10; do
  if command -v "$p" >/dev/null 2>&1; then
    PYBIN="$p"
    break
  fi
done

if [ -z "$PYBIN" ]; then
  # python3 若在 3.10~3.13 范围内也可用
  if command -v python3 >/dev/null 2>&1; then
    ver=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
    minor=$(python3 -c 'import sys; print(sys.version_info.minor)')
    if [ "$minor" -ge 10 ] && [ "$minor" -le 13 ]; then
      PYBIN="python3"
    fi
  fi
fi

if [ -z "$PYBIN" ]; then
  echo "错误：需要 Python 3.10~3.13（你当前的 python3 版本过新或过旧）。"
  echo "macOS 安装方法：brew install python@3.12"
  echo "装好后重跑 ./start.sh 即可。"
  exit 1
fi

echo "使用 $PYBIN"

# 已有 .venv 但 Python 版本不兼容（如用了 3.14 创建）则重建
if [ -d .venv ]; then
  vminor=$(.venv/bin/python -c 'import sys; print(sys.version_info.minor)' 2>/dev/null || echo 0)
  if [ "$vminor" -lt 10 ] || [ "$vminor" -gt 13 ]; then
    echo "现有 .venv 的 Python 版本不兼容，重建..."
    rm -rf .venv
  fi
fi

if [ ! -d .venv ]; then
  echo "首次运行，创建环境..."
  "$PYBIN" -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt
fi

# 检查 TTS 模型文件
if [ ! -f models/kokoro-v1.0.onnx ]; then
  echo "下载 TTS 模型..."
  mkdir -p models
  curl -sL --fail -o models/kokoro-v1.0.onnx \
    https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
  curl -sL --fail -o models/voices-v1.0.bin \
    https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
fi

echo "启动服务（首次启动会自动下载 LLM/ASR 模型，约 3GB）..."
.venv/bin/python server.py
