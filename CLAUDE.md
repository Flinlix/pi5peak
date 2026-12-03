# Workspace: a push-to-talk voice pipeline on this Pi 5 (one git repository)

- `engines/llm/`: Gemma 4 E2B engine (see engines/llm/AGENTS.md)
- `engines/stt/`: parakeet-tdt-0.6b-v3 speech-to-text engine (see engines/stt/AGENTS.md)
- `engines/tts/`: Phonon text-to-speech engine, one model per language (40m: de, fr, es, pt; 31M: en; default voice Jette) (see engines/tts/AGENTS.md)
- `engines/common/`: what the engines share (a file written whole, the stt/tts thread pool, JSON)
- `pipeline/`: push-to-talk STT -> LLM -> TTS pipeline and end-to-end benchmark
- `tools/checks/`: the checks and test harnesses; `tests/`: the tests across parts;
  `scripts/`: the CPU governor and the git hook; `docs/`: the documentation site

Each part has one layout: `include/<lib>/` public headers, `src/`, `tests/` (data in `tests/data/`),
`tools/`, `scripts/`, `research/` (reference runtimes, benchmarks, experiments), `docs/decisions/`
and `docs/reference/`, `results/YYYY-MM-DD-topic/` (indexed in `results/README.md`).

Until 2026-11-24 these were four repositories. The published history starts with one commit
("initial commit", author e-mail the GitHub no-reply address); the full earlier history is the
local branch `history`, which is never pushed.

Main goal (2026-11-24): the shortest time from push-to-talk release (end of the user's
question, STT) to the first audible audio of the reply (TTS). STT and TTS work sentence by
sentence and TTS streams. The engines stay separate libraries (each in its directory under `engines/`,
with its own public headers, build and decisions; what they share, writing a file whole, the
thread pool of stt and tts and JSON, is one library, `engines/common/`, since 2026-12-03), developed together and measured end to end
as the full pipeline (`pipeline/`).
Interruption: pressing push-to-talk at any moment stops playback and generation instantly
and starts STT; reply text that was not played yet is cut from the LLM context.
The approved plan, working style and quality floors are in `docs/history/plan.md`.
Commits name the part they change; run one benchmark at a time.

Checks (2026-11-24): `make check` (no em dash in prose, version agreement, ruff, mypy strict)
and `make test` (every test, needs the models) must pass; the C++ is built with -Werror.
The version is stated once, in pyproject.toml. Development tools: `./install.sh --dev` (.venv).
