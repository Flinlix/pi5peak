#!/bin/sh
# Turn a fresh Raspberry Pi 5 (Raspberry Pi OS / Debian trixie) into the pk build and run
# environment: packages, CPU governor, model, build, pre-converted int8 weights.
set -eu
cd "$(dirname "$0")/.."
sudo apt-get update
sudo apt-get install -y build-essential curl git python3 python3-venv
# CPU governor "performance" at boot (no overclocking)
if [ ! -f /etc/systemd/system/cpu-performance.service ]; then
    sudo tee /etc/systemd/system/cpu-performance.service >/dev/null <<'UNIT'
[Unit]
Description=CPU governor performance
[Service]
Type=oneshot
ExecStart=/bin/sh -c 'for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > $g; done'
[Install]
WantedBy=multi-user.target
UNIT
    sudo systemctl enable --now cpu-performance.service
fi
scripts/fetch-models.sh
make -j4
# first run converts the checkpoint into models/nemo/pk-i8b256.pkw (under a minute, once)
python3 -c "import struct,sys; sys.stdout.buffer.write(b'RIFF'+struct.pack('<I',36+32000)+b'WAVEfmt '+struct.pack('<IHHIIHH',16,1,1,16000,32000,2,16)+b'data'+struct.pack('<I',32000)+bytes(32000))" > /tmp/pk-setup-check.wav
./build/pk transcribe /tmp/pk-setup-check.wav >/dev/null
echo "pk ready (scripts/fetch-data.sh and scripts/setup-reference.sh for the evaluation)"
