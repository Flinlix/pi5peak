# pi5peak: build and test everything from the repository root.
#
#   make          build the engines (with the STT and TTS command lines) and the daemon
#                 (pipeline/build/pi5peak)
#   make check    the static checks: prose, Python lint and types (C++ is built with -Werror)
#   make test     the static checks and every test that needs only the models (./install.sh);
#                 about 2 minutes. The comparisons with the reference runtimes are not part of
#                 it (each part's scripts/setup-reference.sh). The pre-push hook runs it and
#                 make docs.
#
# The Python tools come from the development environment (./install.sh --dev puts them in .venv).

VENV ?= .venv
PYTHON ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
export PYTHONPATH := $(CURDIR)/pipeline/python$(if $(PYTHONPATH),:$(PYTHONPATH))

all:
	$(MAKE) -C pipeline engines
	$(MAKE) -C llm build/g4
	$(MAKE) -C pipeline

check:
	@$(PYTHON) -c "import ruff, mypy" 2>/dev/null || { echo "make check needs the development tools (ruff, mypy): ./install.sh --dev" >&2; exit 1; }
	$(PYTHON) tests/prose_check.py
	$(PYTHON) tests/version_check.py
	$(PYTHON) tests/rules_check.py
	$(PYTHON) -m ruff check .
	$(PYTHON) -m mypy

test: all check
	$(MAKE) -C stt test
	$(MAKE) -C tts test
	$(MAKE) -C llm test tools-check tool-test
	$(MAKE) -C pipeline test
	$(PYTHON) tests/examples_test.py

docs:
	@$(PYTHON) -c "import sphinx" 2>/dev/null || { echo "make docs needs the development tools (Sphinx): ./install.sh --dev" >&2; exit 1; }
	$(PYTHON) -m sphinx -W --keep-going -q -b dirhtml docs build/site

.PHONY: all check test docs
