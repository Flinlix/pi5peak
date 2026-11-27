#!/bin/bash
# a 4 GB Pi: everything but 3600 MB locked away; each run from a cold page cache, --mlock or not
S=SCRATCH
cd ~/inference/pipeline; R=results/mlock4g; mkdir -p $R
sudo -n prlimit --pid $$ --memlock=unlimited:unlimited
avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
sudo -n $S/balloon $((avail - 3600)) > $S/balloon.out &
until grep -q locked $S/balloon.out 2>/dev/null; do sleep 0.5; done
echo "$(cat $S/balloon.out); available now $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MB"
run() { # name extra...
    local name=$1; shift
    sync; sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches'
    build/pi5peak bench "$@" bench/audio/q*.wav > $R/$name.tsv 2> $R/$name.log &
    local pid=$!
    until grep -q '^load' $R/$name.log 2>/dev/null; do sleep 0.1; done
    local r0=$(awk '$3=="mmcblk0"{print $6}' /proc/diskstats) lck=$(awk '/VmLck/{print $2}' /proc/$pid/status)
    wait $pid
    local r1=$(awk '$3=="mmcblk0"{print $6}' /proc/diskstats)
    echo "$name: $(grep '^load' $R/$name.log), locked $((lck/1024)) MB, read during the benchmark $(( (r1-r0)/2048 )) MB; $(tail -n 1 $R/$name.tsv)"
}
run base_r1
run mlock_r1 --mlock
run mlock_r2 --mlock
run base_r2
sudo -n pkill -f "$S/balloon"
