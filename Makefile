PROJECT_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
CACHE_DIR := $(PROJECT_DIR)/.cache
UV_CACHE_DIR := $(CACHE_DIR)/uv
UV_PYTHON_INSTALL_DIR := $(CACHE_DIR)/uv-python
HF_HOME := $(CACHE_DIR)/huggingface
HF_HUB_CACHE := $(HF_HOME)/hub
HUGGINGFACE_HUB_CACHE := $(HF_HUB_CACHE)
TMPDIR := $(CACHE_DIR)/tmp

export UV_CACHE_DIR
export UV_PYTHON_INSTALL_DIR
export HF_HOME
export HF_HUB_CACHE
export HUGGINGFACE_HUB_CACHE
export TMPDIR

CACHE_DIRS := $(UV_CACHE_DIR) $(UV_PYTHON_INSTALL_DIR) $(HF_HOME) \
	$(HF_HUB_CACHE) $(TMPDIR)

all: run


prepare:
	@mkdir -p $(CACHE_DIRS)

install: prepare
	uv sync

run: install
	uv run python -m src

test: prepare
	uv run pytest -q

debug: prepare
	uv run python -m pdb -m src

clean:
	rm -rf .cache .mypy_cache .pytest_cache __pycache__ Qwen3-0.6B
	find src -type d -name '__pycache__' -prune -exec rm -rf {} +

fclean: clean
	rm -rf .venv data/output

lint: prepare
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict: prepare
	uv run flake8 .
	uv run mypy . --strict

env:
	@echo "PROJECT_DIR=$(PROJECT_DIR)"
	@echo "UV_CACHE_DIR=$(UV_CACHE_DIR)"
	@echo "UV_PYTHON_INSTALL_DIR=$(UV_PYTHON_INSTALL_DIR)"
	@echo "HF_HOME=$(HF_HOME)"
	@echo "HF_HUB_CACHE=$(HF_HUB_CACHE)"
	@echo "TMPDIR=$(TMPDIR)"

.PHONY: all prepare install run test debug clean fclean lint lint-strict env
