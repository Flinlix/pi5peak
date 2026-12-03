# pi5peak: build and test everything from the repository root.
#
#   make          build the engines (with the STT and TTS command lines) and the daemon
#                 (pipeline/build/pi5peak)
#   make check    the static checks: prose, Python lint and types (C++ is built with -Werror)
#   make test     the static checks and every test that needs only the models (./install.sh);
#                 about 8 minutes. The comparisons with the reference runtimes are not part of
#                 it (each engine's research/setup-reference.sh). The pre-push hook runs it and
#                 make docs.
#   make sanitize, make fuzz, make mutation, make conversions, make failures, make sequences,
#   make longrun
#                 longer checks, by hand and before a release (docs/guide/development.md)
#
# The Python tools come from the development environment (./install.sh --dev puts them in .venv).

VENV ?= .venv
PYTHON ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
# every step of check and test runs with a time limit (tools/checks/limited.py); only the builds do not
T := python3 tools/checks/limited.py 300
export PYTHONPATH := $(CURDIR)/pipeline/python$(if $(PYTHONPATH),:$(PYTHONPATH))

all:
	$(MAKE) -C pipeline engines
	$(MAKE) -C engines/llm build/g4
	$(MAKE) -C pipeline

check:
	@$(PYTHON) -c "import ruff, mypy" 2>/dev/null || { echo "make check needs the development tools (ruff, mypy): ./install.sh --dev" >&2; exit 1; }
	$(T) $(PYTHON) tools/checks/prose_check.py
	$(T) $(PYTHON) tools/checks/version_check.py
	$(T) $(PYTHON) tools/checks/rules_check.py
	$(T) $(PYTHON) tools/checks/links_check.py
	$(T) $(PYTHON) tools/checks/limits_check.py
	$(T) $(PYTHON) tools/checks/api_check.py
	$(T) $(PYTHON) -m ruff check .
	$(T) $(PYTHON) -m mypy

# the tests that need no model: what GitHub runs on each push, after make check
test-nomodels: all
	$(T) $(PYTHON) tests/limited_test.py
	$(T) $(PYTHON) tools/checks/fuzz.py --replay
	$(MAKE) -C engines/common test-nomodels
	$(MAKE) -C engines/llm test-nomodels
	$(MAKE) -C engines/tts test-nomodels
	$(MAKE) -C pipeline test-nomodels

test: all check
	$(T) $(PYTHON) tests/limited_test.py
	$(T) $(PYTHON) tools/checks/fuzz.py --replay
	$(MAKE) -C engines/common test
	$(MAKE) -C engines/stt test
	$(MAKE) -C engines/tts test
	$(MAKE) -C engines/llm test tool-test
	$(MAKE) -C pipeline test
	$(T) $(PYTHON) tests/conversions_test.py tts-de
	python3 tools/checks/limited.py 900 $(PYTHON) tests/examples_test.py
	$(T) $(PYTHON) tests/docs_examples_test.py

docs:
	@$(PYTHON) -c "import sphinx" 2>/dev/null || { echo "make docs needs the development tools (Sphinx): ./install.sh --dev" >&2; exit 1; }
	$(PYTHON) -m sphinx -W --keep-going -q -b dirhtml docs build/site

# by hand: each can take long, and they use all cores
sanitize:
	python3 tools/checks/sanitize.py

fuzz:
	python3 tools/checks/fuzz.py --models

mutation:
	python3 tools/checks/mutation.py

conversions: all
	$(PYTHON) tests/conversions_test.py

failures:
	$(MAKE) -C pipeline failures

sequences: all
	python3 pipeline/tests/sequence_test.py --seconds 1800

longrun: all
	python3 pipeline/tools/long_run.py

.PHONY: all check test docs sanitize fuzz mutation conversions failures sequences longrun test-nomodels
