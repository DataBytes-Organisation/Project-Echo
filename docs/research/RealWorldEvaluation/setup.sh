#!/bin/bash
set -e

UV_VERSION=0.13.15
PYTHON_VERSION=3.10.22
REPO_URL=https://github.com/DataBytes-Organisation/Project-Echo.git
REPO_COMMIT=f080ee34cdf8be74fdb52aa638e8740b08e01b54
MODEL_FILE=repo/src/production/engine/models/efficientnetv2/efficientnetv2_project_echo.tflite
MODEL_SHA256=81169b254b9adfb5ebf0a2651b0b4a2e0fefdc0f857b314bacbfa57ddde2b50f

export UV_PYTHON_INSTALL_DIR="$PWD/python"
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_BIN=0

echo "Step 1 of 5 :: Downloading uv $UV_VERSION"
mkdir -p tools
curl -LsSf "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz" \
    | tar -xz -C tools --strip-components=1

echo "Step 2 of 5 :: Installing Python $PYTHON_VERSION"
tools/uv python install "$PYTHON_VERSION"

echo "Step 3 of 5 :: Downloading the engine at commit $REPO_COMMIT"
if [ -d repo ]; then
    echo "repo already exists, skipping"
else
    git init -q repo
    git -C repo remote add origin "$REPO_URL"
    git -C repo sparse-checkout set src/production/engine
    git -C repo fetch -q --depth 1 --filter=blob:none origin "$REPO_COMMIT"
    git -C repo -c advice.detachedHead=false checkout -q FETCH_HEAD
fi

echo "Step 4 of 5 :: Checking the model file"
echo "$MODEL_SHA256  $MODEL_FILE" | sha256sum -c -

echo "Step 5 of 5 :: Creating the venv"
if [ -d .venv ]; then
    echo ".venv already exists, skipping"
else
    tools/uv venv -q --python "$PYTHON_VERSION" .venv
    tools/uv pip install -q --python .venv/bin/python -r requirements.txt
fi

echo "Setup finished. Next: source .venv/bin/activate"
