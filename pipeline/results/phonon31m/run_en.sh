#!/bin/bash
# English: Phonon 31M against 40m in the pipeline, alternating, one run at a time (voice Zoey)
cd ~/inference/pipeline; R=results/phonon31m; mkdir -p $R
T=../tts/models
use() { # 31m | 40m
    if [ "$1" = 40m ]; then mv $T/en $T/en.31m && ln -s ~/.cache/pi5peak-probe/m40en $T/en; else [ -L $T/en ] && rm $T/en && mv $T/en.31m $T/en; fi; true
}
run() { # name model
    use $2; mkdir -p $R/$1
    build/pi5peak bench --lang en --voice ../tts/models/voices/NbpkqMVS3CJeq2j8.safetensors --system bench/system_en.txt \
        --save $R/$1 bench/audio_en/q*.wav > $R/$1.tsv 2> $R/$1.log
    use 31m
    echo "$1: $(tail -n 1 $R/$1.tsv)"
}
run m31_r1 31m
run m40_r1 40m
run m40_r2 40m
run m31_r2 31m
run m40_r3 40m
run m31_r3 31m
