#!/bin/sh
# Turn a fresh Raspberry Pi 5 (Raspberry Pi OS / Debian trixie) into the p40 build and run
# environment: packages, CPU governor, models, build, pre-converted weights.
#
#   scripts/setup-pi.sh              # all five languages: de en fr es pt
#   scripts/setup-pi.sh de en        # only these (each is a gated model: scripts/fetch-models.sh)
set -eu
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || set -- de en fr es pt
sudo apt-get update
sudo apt-get install -y build-essential curl git python3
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
scripts/fetch-models.sh "$@"
make -j4
# the first load of each language's checkpoint converts it into models/<lang>/p40-q8-dd0.p40w
# (a few seconds); the first run also primes the voice cache
for lang in "$@"; do
    ./build/p40 say --lang "$lang" -o /tmp/p40-setup-check.wav "Ok." >/dev/null
    echo "models/$lang: ready"
done
echo "p40 ready"
