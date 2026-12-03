#!/bin/bash
# cold load of the pipeline: caches dropped, the disk's reads counted until "load" is printed
cd ~/inference/pipeline
sync; sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches'
r0=$(awk '$3=="mmcblk0"{print $6}' /proc/diskstats)
t0=$(date +%s.%N)
"$@" &
build/pi5peak bench --max 1 bench/audio/q00.wav > /dev/null 2> $S_LOG &
pid=$!
until grep -q '^load' $S_LOG 2>/dev/null; do sleep 0.05; done
r1=$(awk '$3=="mmcblk0"{print $6}' /proc/diskstats)
wait $pid
echo "$(grep '^load' $S_LOG), read $(( (r1-r0)/2048 )) MB"
