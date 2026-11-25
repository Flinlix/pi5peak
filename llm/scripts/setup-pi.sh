#!/usr/bin/env bash
# Initialize a fresh Raspberry Pi 5 (Raspberry Pi OS / Debian trixie, aarch64) for g4.
# Idempotent: safe to run again. Steps: packages, CPU governor, models, build, weight
# conversion, optional systemd service (G4_SERVICE=1).
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== packages"
sudo apt-get update -y
sudo apt-get install -y --no-install-recommends \
  git cmake ninja-build build-essential clang lld libomp-dev \
  linux-perf python3-numpy curl ca-certificates

echo "== CPU governor: performance (persistent via systemd unit)"
sudo tee /etc/systemd/system/cpu-performance.service >/dev/null <<'UNIT'
[Unit]
Description=Set CPU governor to performance
[Service]
Type=oneshot
ExecStart=/bin/sh -c 'for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > $g; done'
[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --now cpu-performance.service

echo "== models"
./scripts/fetch-models.sh

echo "== build"
make -j4

echo "== convert to the engine's weight file (one time, ~75 s on an SD card)"
if [ ! -s models/gemma4-e2b.g4w ] || [ models/gemma-4-E2B-it-Q4_0.gguf -nt models/gemma4-e2b.g4w ]; then
  ./build/g4 convert models/gemma-4-E2B-it-Q4_0.gguf models/assistant/model.safetensors models/gemma4-e2b.g4w
fi

if [ "${G4_SERVICE:-0}" = "1" ]; then
  echo "== systemd service g4 (listens on 127.0.0.1:8765, eager speculation on)"
  sudo tee /etc/systemd/system/g4.service >/dev/null <<UNIT
[Unit]
Description=g4: Gemma 4 E2B LLM stage for the voice pipeline
After=cpu-performance.service
[Service]
User=$(id -un)
WorkingDirectory=$(pwd)
ExecStart=$(pwd)/build/g4 serve $(pwd)/models/gemma4-e2b.g4w --eager --mlock --listen 127.0.0.1:8765
Restart=on-failure
Nice=-5
LimitMEMLOCK=infinity
[Install]
WantedBy=multi-user.target
UNIT
  sudo systemctl daemon-reload
  sudo systemctl enable --now g4.service
fi
echo "done"
