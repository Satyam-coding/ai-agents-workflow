#!/usr/bin/env bash
set -e

echo "==============================================="
echo "  LANGGRAPH STUDIO – FULL CLEAN INSTALL SCRIPT  "
echo "==============================================="

echo "➡️ Removing any broken python3.11 binary..."
sudo rm -f /usr/bin/python3.11 || true

echo "➡️ Installing minimal build dependencies..."
sudo apt install -y \
  build-essential \
  libssl-dev \
  zlib1g-dev \
  libbz2-dev \
  libreadline-dev \
  libsqlite3-dev \
  wget \
  curl \
  xz-utils \
  tk-dev \
  libffi-dev \
  liblzma-dev

echo "➡️ Downloading Python 3.11.9 source..."
cd /tmp
rm -rf Python-3.11.9*
wget https://www.python.org/ftp/python/3.11.9/Python-3.11.9.tgz

echo "➡️ Building Python 3.11.9 (this takes a few minutes)..."
tar -xf Python-3.11.9.tgz
cd Python-3.11.9
./configure --enable-optimizations
make -j$(nproc)

echo "➡️ Installing Python 3.11.9 safely (altinstall)..."
sudo make altinstall

echo "➡️ Verifying Python install..."
/usr/local/bin/python3.11 --version

echo "➡️ Creating clean virtual environment..."
cd ~/learn/agents
rm -rf venv311
/usr/local/bin/python3.11 -m venv venv311
source venv311/bin/activate

echo "➡️ Upgrading pip..."
pip install -U pip setuptools wheel
