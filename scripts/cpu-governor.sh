#!/usr/bin/env bash
# The CPU governor "performance", now and at every boot (no overclocking), by a systemd unit.
# install.sh and each part's scripts/setup-pi.sh run it.
set -euo pipefail
sudo tee /etc/systemd/system/cpu-performance.service >/dev/null <<'UNIT'
[Unit]
Description=CPU governor performance
[Service]
Type=oneshot
ExecStart=/bin/sh -c 'for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > $g; done'
[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --now cpu-performance.service
echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
