#!/usr/bin/env bash
# Create a dedicated conda environment with all BigCodeBench test dependencies.
# We install the libraries directly (not the bigcodebench package itself) to avoid
# torch version conflicts from the base environment constraints.
set -euo pipefail

CONDA=${CONDA_ROOT:-$(conda info --base 2>/dev/null || echo path_to_miniconda3)}
ENV_NAME=bcb
PY=$CONDA/envs/$ENV_NAME/bin/python

echo "=== Creating conda env '$ENV_NAME' with Python 3.11 ==="
$CONDA/bin/conda create -y -n $ENV_NAME python=3.11 || true

# Clear PIP_CONSTRAINT for all installs — the system constraint file pins packages
# to specific RAPIDS/CUDA nightly versions that conflict with a clean Python env.
export PIP_CONSTRAINT=

echo "=== Upgrading pip ==="
$PY -m pip install --upgrade pip --no-cache-dir

echo "=== Installing BCB test dependencies ==="

# Core scientific
$PY -m pip install --no-cache-dir \
    numpy pandas scipy matplotlib seaborn sympy statsmodels

# ML
$PY -m pip install --no-cache-dir \
    scikit-learn scikit-image

# Vision
$PY -m pip install --no-cache-dir \
    pillow opencv-python-headless

# NLP / text
$PY -m pip install --no-cache-dir \
    nltk gensim textblob wordcloud wordninja python-Levenshtein natsort chardet regex

# Audio / signal
$PY -m pip install --no-cache-dir \
    librosa soundfile

# Geo / mapping
$PY -m pip install --no-cache-dir \
    geopandas shapely folium geopy

# Web / network
$PY -m pip install --no-cache-dir \
    flask flask-login flask-mail flask-restful flask-wtf werkzeug wtforms \
    django requests requests-mock beautifulsoup4 lxml pyquery

# Crypto / security
$PY -m pip install --no-cache-dir \
    pycryptodome cryptography rsa blake3

# Data formats / office
$PY -m pip install --no-cache-dir \
    openpyxl xlwt xlrd python-docx xmltodict pyyaml

# Utilities
$PY -m pip install --no-cache-dir \
    faker pytz holidays psutil prettytable texttable \
    pyfakefs python-dateutil pytesseract

# torch CPU-only (no CUDA needed for BCB test execution)
$PY -m pip install --no-cache-dir \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# tensorflow CPU
$PY -m pip install --no-cache-dir \
    tensorflow-cpu keras

echo ""
echo "=== Done. BCB_PYTHON=$PY ==="
echo "This is already set as the default in run_round_mix.sh."
