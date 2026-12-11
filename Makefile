.DEFAULT_GOAL := help

## project ID
PROJECT := invoices-manager

##----------------------------------------------------------------------------
##
##  env files
##
##----------------------------------------------------------------------------

## project env file
ENV_FILE := .envrc
export ENV_FILE
APPLICATION = $(PROJECT)
export APPLICATION

## import .env files
##
## -- project level
$(shell touch $(ENV_FILE))
include $(ENV_FILE)

##----------------------------------------------------------------------------
##
## 	Other identifiers
##
##----------------------------------------------------------------------------

# python version
PYTHON_VERSION := 3.15.0

##----------------------------------------------------------------------------
##
## 	Makefile config
##
##----------------------------------------------------------------------------

## IMPORTANT - stop on first subcommand error
.SHELLFLAGS = -ec

##
## for commands that differ by OS or shell, for example:
##
##		ifeq ($(OS),Darwin)
##			## do OSX thing
##		else
##			## do non-OSX thing
##		endifset
##
OS := $(shell uname)
SHELL := $(shell which bash || which ash)

##
## for recursive make calls within this file, use `${MAKE}` not `make`
## -- see https://www.gnu.org/software/make/manual/make.html#MAKE-Variable
##
MAKE := ${MAKE} --no-print-directory

##----------------------------------------------------------------------------
##
## 	ANSI text colors
##
##----------------------------------------------------------------------------

TEXT_RESET := \033[0m
export TEXT_RESET
TEXT_YELLOW := \033[33m
export TEXT_YELLOW
TEXT_GREEN := \033[32m
export TEXT_GREEN
TEXT_PURPLE := \033[35m
export TEXT_PURPLE
TEXT_CYAN := \033[36m
export TEXT_CYAN
TEXT_BLUE := \033[34m
export TEXT_BLUE
TEXT_RED := \033[31m
export TEXT_RED
TEXT_BOLD := \033[01m
export TEXT_BOLD

##----------------------------------------------------------------------------
##@ General targets
##----------------------------------------------------------------------------

.PHONY: help
help: ##@ show this help
	@grep -hE '^[a-zA-Z_-]+:.*##@' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*##@ "}; {printf "$(TEXT_CYAN)%-22s$(TEXT_RESET) %s\n", $$1, $$2}'

##----------------------------------------------------------------------------
##@ Local virtual environment & container builds
##----------------------------------------------------------------------------


.PHONY: install
install: ##@ install python dependencies (dev included)
	@uv sync --all-groups

.PHONY: check-ocr-deps
check-ocr-deps: ##@ install Tesseract OCR with Polish language data (macOS / Homebrew)
	@tesseract --list-langs | grep -qx pol && echo "tesseract: pol OK"

.PHONY: setup
setup: install ocr-deps ##@ install everything needed to run the app

.PHONY: clean
clean: ##@ remove the virtual env
	rm -fR ./.venv/ || true

##----------------------------------------------------------------------------
##@ Project chores
##----------------------------------------------------------------------------

###########
# linting #
###########
 
.PHONY: lint
lint: ##@ lint the codebase
	@${MAKE} lint-ruff

.PHONY: lint-fix
lint-fix: ##@ attempt to fix all fixable linting issues
	@${MAKE} lint-ruff-fix

.PHONY: lint-ruff
lint-ruff: ##@ lint python files 
	@uv run ruff check --config pyproject.toml

.PHONY: lint-ruff-fix
lint-ruff-fix: ##@ fix linting issues in python files 
	@uv run ruff check --fix

.PHONY: lint-ruff-fix-unsafe
lint-ruff-fix-unsafe: ##@ fix linting issues in python files that may not work (including fixing relative imports)
	@uv run ruff check --fix --unsafe-fixes

###########
# testing #
###########

.PHONY: test
test: ##@ run unit tests
	@uv run --no-sync pytest

##############
# formatting #
##############

.PHONY: format
format: ##@ check the codebase for any formatting violations
	@${MAKE} format-ruff

.PHONY: typecheck
typecheck: ##@ run typecheck for python files
	@${MAKE} typecheck-python

.PHONY: format-fix
format-fix: ##@ format the codebase
	@${MAKE} format-ruff-fix

.PHONY: fix
# An alias for format-fix
fix:
	@${MAKE} format-fix

.PHONY: format-ruff
format-ruff: ##@ check the formatting of python files
	@uv run ruff format --diff

.PHONY: format-ruff-fix
format-ruff-fix: ##@ format python files
	@uv run ruff format

.PHONY: typecheck-python
typecheck-python: ##@ typecheck python files
	@uv run ty check

##----------------------------------------------------------------------------
##@ Invoices
##----------------------------------------------------------------------------

CLI := uv run invoices-manager

## extra arguments for verify, e.g. make verify VERIFY_ARGS="'Fv okap .pdf' --provider bedrock"
VERIFY_ARGS ?= --needs-review

.PHONY: ui
ui: ##@ start the Streamlit web UI
	@$(CLI) ui

.PHONY: scan
scan: ##@ list documents in the data dir with their status
	@$(CLI) scan

.PHONY: extract
extract: ##@ extract metadata for new documents (text layer / OpenCV+Tesseract OCR)
	@$(CLI) extract

.PHONY: extract-force
extract-force: ##@ re-extract every document (manual overrides are kept)
	@$(CLI) extract --force

.PHONY: dedup
dedup: ##@ show duplicate documents
	@$(CLI) dedup

.PHONY: verify
verify: ##@ verify with a VLM (default: documents needing review; see VERIFY_ARGS)
	@$(CLI) verify $(VERIFY_ARGS)

.PHONY: summary
summary: ##@ print the cost summary (grand total + per buyer, net/VAT/gross per rate)
	@$(CLI) summary

.PHONY: summary-csv
summary-csv: ##@ write the cost summary to summary.csv
	@$(CLI) summary --format csv --output summary.csv

.PHONY: summary-json
summary-json: ##@ write the cost summary to summary.json
	@$(CLI) summary --format json --output summary.json

.PHONY: check
check: ##@ format check, lint, typecheck and tests
	@${MAKE} format
	@${MAKE} lint
	@${MAKE} typecheck
	@${MAKE} test

.PHONY: clean-cache
clean-cache: ##@ delete extraction cache, VLM results AND manual overrides
	rm -rf .cache/invoices

