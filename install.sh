#!/usr/bin/env bash
# install.sh: set up the push-to-talk voice pipeline on a fresh Raspberry Pi 5
# (Raspberry Pi OS / Debian trixie, 64-bit). Idempotent: running it again skips the packages,
# downloads, Python install and weight conversion already in place (and needs no network then),
# and runs the end-to-end check again (unless --no-check). Run it from the repository as the
# user who will run the pipeline (not as root).
#
#   ./install.sh [--dev] [--webui-service] [--no-voices] [--languages LIST] [--no-check]
#
#   --webui-service  also install and start a systemd service for the web UI on all interfaces
#                    (https://<pi>:8080, self-signed certificate, an access key: the address
#                    with ?key=... and the certificate's SHA-256 fingerprint are in
#                    journalctl -u pi5peak-webui; to revoke the key: rm ~/.cache/pi5peak-webui/key
#                    and sudo systemctl restart pi5peak-webui)
#   --no-voices      only the default voice (Jette) instead of all 102 catalog voices (26 MB);
#                    not with --dev, as the tests switch between voices
#   --languages LIST the languages to speak, comma-separated (default: de,en,fr,es,pt; German is
#                    always included): one speech model each (~120 MB, ~220 MB once converted);
#                    with --dev it must include en, as the tests switch to an English voice. A run
#                    without it takes the list of the last run that had it
#   --no-check       skip the end-to-end check at the end
#   --dev            also the development tools (linter, type checker, docs) in .venv, which
#                    make check and make test need, and the pre-push hook that runs make test
#                    and make docs
#
# Needs: internet, ~14 GB free disk (~11 GB stay), sudo, and a Hugging Face read token with
# access to the gated TTS models gradium/phonon-40m-<lang> of the chosen languages (accept the
# terms on each page, https://huggingface.co/gradium/phonon-40m-de and -fr, -es, -pt, first;
# those models are CC BY-NC 4.0, non-commercial use only; English is Phonon 31M,
# gradium/phonon-31m-en, Apache-2.0, not gated). The token is taken from
# $HF_TOKEN (for this run only, not stored), else from ~/.cache/huggingface/token, else asked
# for (and then stored there once it is checked); it is only needed while a gated TTS model is
# not downloaded yet.
#
# Steps: packages, CPU governor "performance" at boot (no overclocking), audio/gpio groups,
# the priority limits (the daemon runs at nice -10 beside other programs, its playback thread
# at a real-time priority),
# token check, models (STT parakeet-tdt-0.6b-v3, LLM Gemma 4 E2B QAT Q4_0 + MTP drafter, TTS
# Phonon 40m, one per language, 31M for English, + voices), build, weight conversion, check (one spoken question
# end to end).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

WEBUI_SERVICE=0 VOICES=all CHECK=1 DEV=0 LANGS="de en fr es pt" want_langs=0 langs_given=0
# the --languages of the last run that had it: a plain re-run (as troubleshooting advises) must
# not ask for the gated models of languages the user left out
LANGS_FILE=tts/models/.install-languages
parse_langs() { # comma- or space-separated list -> LANGS (German first, always)
    LANGS="de"
    for l in $(printf '%s' "$1" | tr ',' ' '); do
        case "$l" in de) ;; en|fr|es|pt) LANGS="$LANGS $l" ;; *) echo "--languages: no model for '$l' (de en fr es pt)" >&2; exit 2 ;; esac
    done
}
for a in "$@"; do
    if [ "$want_langs" = 1 ]; then
        parse_langs "$a"; langs_given=1
        want_langs=0; continue
    fi
    case "$a" in
        --languages) want_langs=1 ;;
        --webui-service) WEBUI_SERVICE=1 ;;
        --no-voices) VOICES=default ;;
        --no-check) CHECK=0 ;;
        --dev) DEV=1 ;;
        -h|--help) sed -n '2,/^set -/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option $a (see --help)" >&2; exit 2 ;;
    esac
done
[ "$want_langs" = 0 ] || { echo "--languages needs a list, e.g. --languages de,en" >&2; exit 2; }
if [ "$langs_given" = 0 ] && [ -s "$LANGS_FILE" ]; then
    parse_langs "$(cat "$LANGS_FILE")"
    echo "languages: $LANGS (those of the last --languages, in $LANGS_FILE; --languages changes them)"
fi
step() { printf '\n== %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
# the tests switch to voices other than Jette, so make test would fail on such an install
[ "$DEV" = 0 ] || [ "$VOICES" = all ] || die "--dev needs all voices (the tests switch between them): leave out --no-voices"
case " $LANGS " in *" en "*) ;; *) [ "$DEV" = 0 ] || die "--dev needs English (the tests switch to an English voice): add en to --languages" ;; esac
if [ "$langs_given" = 1 ]; then mkdir -p tts/models; printf '%s\n' "$LANGS" > "$LANGS_FILE"; fi

step "system"
[ "$(id -u)" != 0 ] || die "run as the user who will run the pipeline, not as root (sudo is used where needed)"
[ "$(uname -m)" = aarch64 ] || die "needs a 64-bit OS (uname -m is $(uname -m), not aarch64)"
model=$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || echo unknown)
echo "board: $model"
case "$model" in *"Raspberry Pi 5"*) ;; *) echo "warning: built and measured on a Raspberry Pi 5 (Cortex-A76); other boards may not run the code" ;; esac
mem_mb=$(awk '/MemTotal/ {print int($2 / 1024)}' /proc/meminfo)
echo "memory: $mem_mb MB"
[ "$mem_mb" -ge 7000 ] || echo "note: on a 4 GB Pi 5 the assistant runs, with the first audio about 0.3 s later than on 8 GB (pipeline decision 0007)"
free_gb=$(df -Pk "$ROOT" | awk 'NR == 2 {print int($4 / 1048576)}')
echo "free disk: $free_gb GB"
have_models() { [ -s llm/models/gemma4-e2b.g4w ] && [ -s stt/models/nemo/model_weights.ckpt ]; }
if ! have_models; then
    # ~14 GB in all, less what an earlier run has downloaded or converted already
    there_gb=$( (du -ck llm/models/gemma-4-E2B-it-Q4_0.gguf* llm/models/assistant/* llm/models/gemma4-e2b.g4w \
        stt/models/parakeet-tdt-0.6b-v3.nemo* stt/models/nemo/model_weights.ckpt stt/models/nemo/pk-i8b256.pkw \
        tts/models/*/model.safetensors tts/models/*/p40-q8-dd0.p40w 2>/dev/null || true) | awk 'END {print int($1 / 1048576)}')
    need_gb=$((14 - there_gb))
    [ "$free_gb" -ge "$need_gb" ] || die "needs ~$need_gb GB free disk for the models (has $free_gb GB)"
fi

step "packages"
PACKAGES="build-essential git curl ca-certificates python3 python3-venv python3-jinja2 libasound2-dev alsa-utils openssl"
missing=$(for p in $PACKAGES; do dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q 'ok installed' || echo "$p"; done)
if [ -n "$missing" ]; then
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends $PACKAGES
else
    echo "installed: $PACKAGES"
fi

step "CPU governor: performance at boot (no overclocking)"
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

step "groups: audio (ALSA devices), gpio (push-to-talk button)"
relogin=0
for g in audio gpio; do
    getent group "$g" >/dev/null || continue
    # the group database, not this process: usermod takes effect only at the next login, so a
    # re-run before it would add the user again
    if ! id -nG "$(id -un)" | tr ' ' '\n' | grep -qx "$g"; then
        sudo usermod -aG "$g" "$(id -un)"; echo "added $(id -un) to $g"
    fi
    # this login's groups were fixed when it began (a group added now or by an earlier run)
    id -nG | tr ' ' '\n' | grep -qx "$g" || relogin=1
done
[ "$relogin" = 0 ] || echo "note: the new groups apply after the next login"

step "priority: the user may run the pipeline at nice -10 and its playback at real-time priority"
# beside another program on the Pi the pipeline takes the cores first (pipeline decision 0033);
# limits.d is read at login (like the groups above), the systemd unit below sets its own
LIMITS=/etc/security/limits.d/pi5peak.conf
want="$(id -un) - nice -10
$(id -un) - rtprio 20"
if [ "$(cat "$LIMITS" 2>/dev/null)" != "$want" ]; then
    echo "$want" | sudo tee "$LIMITS" >/dev/null
    echo "wrote $LIMITS (from the next login on)"
    relogin=1
else
    echo "in place: $LIMITS"
fi

step "Hugging Face token (the TTS models are gated)"
TOKEN_FILE="$HOME/.cache/huggingface/token"
missing=""
for l in $LANGS; do
    [ "$l" != en ] || continue   # Phonon 31M English is not gated
    for f in config.json tokenizer.json model.safetensors; do [ -s "tts/models/$l/$f" ] || { missing="$missing $l"; break; }; done
done
if [ -z "$missing" ]; then
    echo "the gated TTS models are downloaded ($LANGS); no token needed"
else
    # HF_TOKEN first, so a token set for this run wins over a stored one
    tok="${HF_TOKEN:-}" from="the token in HF_TOKEN"
    if [ -z "$tok" ] && [ -s "$TOKEN_FILE" ]; then tok=$(cat "$TOKEN_FILE") from="the token in $TOKEN_FILE"; fi
    if [ -z "$tok" ] && [ -t 0 ]; then
        echo "Accept the terms (CC BY-NC 4.0: non-commercial use only) on each of"
        for l in $missing; do echo "  https://huggingface.co/gradium/phonon-40m-$l"; done
        echo "then create a read token on https://huggingface.co/settings/tokens."
        read -r -s -p "Hugging Face token: " tok; echo
        from="the token entered"
    fi
    [ -n "$tok" ] || die "no Hugging Face token: set HF_TOKEN or write it to $TOKEN_FILE"
    # the token goes to curl on stdin, not on its command line, which other users can read
    for l in $missing; do
        code=$(printf 'Authorization: Bearer %s\n' "$tok" | curl -s -o /dev/null -w '%{http_code}' -I -L -H @- \
            "https://huggingface.co/gradium/phonon-40m-$l/resolve/main/config.json" || true)
        case "$code" in
            200) echo "access to gradium/phonon-40m-$l: ok" ;;
            401) die "$from is not valid (HTTP 401): set HF_TOKEN to a valid read token, or remove $TOKEN_FILE to be asked for one" ;;
            403) leave=""; [ "$l" = de ] || leave=", or leave $l out with --languages (e.g. --languages de; --dev needs en)"
                 die "no access to gradium/phonon-40m-$l with $from yet: accept its terms on https://huggingface.co/gradium/phonon-40m-$l, set HF_TOKEN to the token of an account that has$leave (HTTP 403)" ;;
            *) die "cannot reach huggingface.co (HTTP $code)" ;;
        esac
    done
    # a token entered is stored once it is checked, as tts/scripts/fetch-models.sh reads it there;
    # one in HF_TOKEN is not (the script reads HF_TOKEN first), and a stored token (huggingface-cli
    # login writes the same file) is never overwritten, as it is read before one is asked for
    if [ "$from" = "the token entered" ]; then
        mkdir -p "$(dirname "$TOKEN_FILE")"
        (umask 077; printf '%s' "$tok" > "$TOKEN_FILE")
    fi
fi

step "models: STT (parakeet-tdt-0.6b-v3, 2.4 GB)"
stt/scripts/fetch-models.sh
rm -f stt/models/parakeet-tdt-0.6b-v3.nemo   # unpacked into stt/models/nemo; the archive is not needed
step "models: LLM (Gemma 4 E2B QAT Q4_0 + MTP drafter, 2.9 GB)"
llm/scripts/fetch-models.sh
step "models: TTS (one per language: $LANGS; Phonon 40m, 31M for English; voices)"
# shellcheck disable=SC2086  # one argument per language
tts/scripts/fetch-models.sh $LANGS
if [ "$VOICES" = all ]; then tts/scripts/fetch-voices.sh; fi

step "Python: the pi5peak package in .venv (editable: it finds the daemon in this checkout)"
[ -x .venv/bin/python ] || python3 -m venv .venv
extras=""; [ "$DEV" = 0 ] || extras="dev docs"
# installed already: the package at the version pyproject.toml states, and every package the
# extras name; pip, which needs the network, then runs only when something is missing
if ! .venv/bin/python - $extras <<'PY' 2>/dev/null; then
import importlib.metadata as m, re, sys, tomllib
p = tomllib.load(open("pyproject.toml", "rb"))["project"]
if m.version("pi5peak") != p["version"]:
    sys.exit(1)
for extra in sys.argv[1:]:
    for req in p["optional-dependencies"][extra]:
        m.version(re.match(r"[A-Za-z0-9_.-]+", req).group())
PY
    .venv/bin/python -m pip install -q --upgrade pip
    if [ "$DEV" = 1 ]; then
        .venv/bin/python -m pip install -q -e ".[dev,docs]"
    else
        .venv/bin/python -m pip install -q -e .
    fi
fi
if [ "$DEV" = 1 ]; then
    git config core.hooksPath hooks
    echo "development tools installed; the pre-push hook runs make test and make docs"
fi
.venv/bin/python -c "import pi5peak; print('pi5peak', pi5peak.__version__)"

step "build"
make -C pipeline engines -j4
make -C llm build/g4 -j4
make -C pipeline -j4

step "weights: the LLM's weight file (one time, ~1-2 min)"
if [ ! -s llm/models/gemma4-e2b.g4w ] || [ llm/models/gemma-4-E2B-it-Q4_0.gguf -nt llm/models/gemma4-e2b.g4w ]; then
    llm/build/g4 convert llm/models/gemma-4-E2B-it-Q4_0.gguf llm/models/assistant/model.safetensors llm/models/gemma4-e2b.g4w
else
    echo "llm/models/gemma4-e2b.g4w is up to date"
fi
step "weights: the TTS weight file of each language (one time, a few seconds each)"
for l in $LANGS; do
    if [ -s "tts/models/$l/p40-q8-dd0.p40w" ]; then echo "tts/models/$l: up to date"; continue; fi
    # the engine writes the file on its first load: one short sentence loads it
    out=$(mktemp --suffix=.wav)
    tts/build/p40 say --model "tts/models/$l" --lang "$l" --voice tts/models/voices/4Mn9VfG2wsLLEzi5.safetensors -o "$out" "Ok." >/dev/null
    rm -f "$out"
    echo "tts/models/$l: converted"
done

if [ "$CHECK" = 1 ]; then
    step "check: one spoken question end to end (the first run also writes the STT weight file, under a minute)"
    out=$(cd pipeline && ./build/pi5peak bench bench/audio/q13.wav 2>&1) || { echo "$out"; die "the end-to-end check failed"; }
    echo "$out" | tail -n 4
    echo "$out" | grep -q "Canberra" || { echo "$out"; die "the check ran but the reply does not answer the question"; }
    echo "check: ok"
fi

if [ "$WEBUI_SERVICE" = 1 ]; then
    step "web UI service (pi5peak-webui, https port 8080)"
    mkdir -p "$HOME/.cache"   # a ReadWritePaths entry that does not exist stops the unit from starting
    UROOT=${ROOT//%/%%}   # % is special in a unit (a space is not, in quotes)
    sudo tee /etc/systemd/system/pi5peak-webui.service >/dev/null <<UNIT
[Unit]
Description=pi5peak web UI (the voice pipeline with browser microphone, button and speaker)
After=network-online.target cpu-performance.service
Wants=network-online.target
[Service]
User=$(id -un)
WorkingDirectory=$UROOT/pipeline
ExecStart=/usr/bin/python3 "$UROOT/pipeline/webui/server.py" --tls --port 8080
Restart=on-failure
# the daemon raises its own priority within these (pipeline decision 0033)
LimitNICE=-10
LimitRTPRIO=20
# it listens on the network, so it may write only what it writes: its certificate and key and
# the voice cache (~/.cache), and the weight files the engines write next to the models on their
# first load; the sound devices and the GPIO button stay reachable (no PrivateDevices)
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ReadWritePaths="$HOME/.cache" "$UROOT/stt/models" "$UROOT/llm/models" "$UROOT/tts/models"
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectControlGroups=yes
RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6
[Install]
WantedBy=multi-user.target
UNIT
    sudo systemctl daemon-reload
    sudo systemctl enable --now pi5peak-webui.service
    sudo systemctl restart pi5peak-webui.service
fi

step "done"
ip=$(hostname -I 2>/dev/null | awk '{print $1}')
if [ "$WEBUI_SERVICE" = 1 ]; then
    # the service holds port 8080, so the manual start would fail there
    webui="the service pi5peak-webui on https://${ip:-<pi>}:8080; its address with the access key, and the certificate fingerprint to compare with the browser's: journalctl -u pi5peak-webui"
else
    webui="python3 pipeline/webui/server.py --tls     then the address it prints (https://${ip:-<pi>}:8080/?key=...)"
fi
cat <<EOF
The pipeline is ready in $ROOT.

  Web UI:     $webui
  Python API: source .venv/bin/activate, then from pi5peak import Pi5peak (examples/)
  Benchmark:  cd pipeline && ./build/pi5peak bench --tools bench/audio/q*.wav
EOF
if [ "$DEV" = 1 ]; then
    echo "  Tests:      make test (also before every push, with make docs)"
else
    echo "  Tests:      make test needs the development tools: ./install.sh --dev"
fi
[ "$relogin" = 0 ] || echo "Log out and in again (or reboot) before using the ALSA devices or the GPIO button (and for the priority limits outside the web UI service)."
