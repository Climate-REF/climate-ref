# Makefile to help automate key steps

.DEFAULT_GOAL := help
# Will likely fail on Windows, but Makefiles are in general not Windows
# compatible so we're not too worried
TEMP_FILE := $(shell mktemp)

# Workers used by the parallel test run.
PYTEST_WORKERS ?= 4

# A helper script to get short descriptions of each target in the Makefile
define PRINT_HELP_PYSCRIPT
import re, sys

for line in sys.stdin:
	match = re.match(r'^([\$$\(\)a-zA-Z_-]+):.*?## (.*)$$', line)
	if match:
		target, help = match.groups()
		print("%-30s %s" % (target, help))
endef
export PRINT_HELP_PYSCRIPT


.PHONY: help
help:  ## print short description of each target
	@python3 -c "$$PRINT_HELP_PYSCRIPT" < $(MAKEFILE_LIST)

.PHONY: pre-commit
pre-commit:  ## run all the linting checks of the codebase
	uv run pre-commit run --all-files


.PHONY: mypy
mypy:  ## run mypy on the codebase
	uv run mypy packages

.PHONY: lint-imports
lint-imports:  ## check the import layers between packages
	uv run lint-imports

.PHONY: clean
clean:  ## clean up temporary files
	rm -rf site dist build
	rm -rf .coverage .coverage.*

.PHONY: clean-sample-data
clean-sample-data:  ## clean up the sample data
	rm -rf tests/test-data/sample-data

.PHONY: build
build: clean  ## build the packages to be deployed to PyPI
	cp LICENCE NOTICE packages/climate-ref
	cp LICENCE NOTICE packages/climate-ref-core
	cp LICENCE NOTICE packages/climate-ref-celery
	cp LICENCE NOTICE packages/climate-ref-esmvaltool
	cp LICENCE NOTICE packages/climate-ref-ilamb
	cp LICENCE NOTICE packages/climate-ref-pmp
	cp LICENCE NOTICE packages/climate-ref-example
	uv build --package climate-ref --no-sources
	uv build --package climate-ref-core --no-sources
	uv build --package climate-ref-celery --no-sources
	uv build --package climate-ref-esmvaltool --no-sources
	uv build --package climate-ref-ilamb --no-sources
	uv build --package climate-ref-pmp --no-sources
	uv build --package climate-ref-example --no-sources

.PHONY: ruff-fixes
ruff-fixes:  ## fix the code using ruff
	uv run ruff check --fix
	uv run ruff format

# Coverage is collected with `coverage run` (rather than pytest-cov) so that
# module-level code in entry-point plugins is tracked from process start.
# Each target writes a parallel-compatible data file. The `test` target combines
# the files before reporting.
# Set COVERAGE=0 to run the tests without it.
COVERAGE ?= 1
run-pytest = $(if $(filter 0,$(COVERAGE)),python,coverage run --source=$(1)) -m pytest

.PHONY: test-ref
test-ref: test-ref-unit test-ref-integration  ## run all the climate-ref tests (unit + integration)

.PHONY: test-ref-unit
test-ref-unit:  ## run the climate-ref unit tests (+ src doctests)
	uv run --package climate-ref \
		$(call run-pytest,packages/climate-ref/src) packages/climate-ref \
		--ignore=packages/climate-ref/tests/integration \
		-r a -v --doctest-modules --durations=0 --durations-min=1

# Fraction of the production database size to synthesise. 1 is about 8 GB and takes a few minutes to build.
REF_PERF_SCALE ?= 0.1

.PHONY: test-reader-perf
test-reader-perf:  ## run the reader performance tests against a synthetic database (REF_PERF_SCALE=1 for full size)
	REF_PERF_SCALE=$(REF_PERF_SCALE) uv run --package climate-ref \
		pytest packages/climate-ref/tests/perf -r a -v

.PHONY: test-ref-integration
test-ref-integration:  ## run the climate-ref integration tests
	uv run --package climate-ref \
		$(call run-pytest,packages/climate-ref/src) packages/climate-ref/tests/integration \
		-r a -v --durations=20

.PHONY: test-core
test-core:  ## run the tests
	uv run --package climate-ref-core \
		$(call run-pytest,packages/climate-ref-core/src) packages/climate-ref-core \
		-r a -v --doctest-modules --durations=20

.PHONY: test-celery
test-celery:  ## run the tests
	uv run --package climate-ref-celery \
		$(call run-pytest,packages/climate-ref-celery/src) packages/climate-ref-celery \
		-r a -v --doctest-modules --durations=20

.PHONY: test-diagnostic-example
test-diagnostic-example:  ## run the tests
	uv run --package climate-ref-example \
		$(call run-pytest,packages/climate-ref-example/src) packages/climate-ref-example \
		-r a -v --doctest-modules --durations=20

.PHONY: test-diagnostic-esmvaltool
test-diagnostic-esmvaltool:  ## run the tests
	uv run --package climate-ref-esmvaltool \
		$(call run-pytest,packages/climate-ref-esmvaltool/src) packages/climate-ref-esmvaltool \
		-r a -v --doctest-modules --durations=20

.PHONY: test-diagnostic-ilamb
test-diagnostic-ilamb:  ## run the tests
	uv run ref datasets fetch-data --registry ilamb-test
	uv run --package climate-ref-ilamb \
		$(call run-pytest,packages/climate-ref-ilamb/src) packages/climate-ref-ilamb \
		-r a -v --doctest-modules --durations=20

.PHONY: test-diagnostic-pmp
test-diagnostic-pmp:  ## run the tests
	uv run --package climate-ref-pmp \
		$(call run-pytest,packages/climate-ref-pmp/src) packages/climate-ref-pmp \
		-r a -v --doctest-modules --durations=20

.PHONY: test-integration
test-integration:  ## run the integration tests
	uv run \
		pytest tests \
		-r a -v --durations=20

.PHONY: test-integration-slow
test-integration-slow:  ## run the integration tests, including the slow tests which may take a while
	uv run \
		pytest tests --slow \
		-r a -v --durations=20

.PHONY: test-diagnostics
test-diagnostics: test-diagnostic-example test-diagnostic-esmvaltool test-diagnostic-ilamb test-diagnostic-pmp

.PHONY: test-executors
test-executors: test-celery

.PHONY: regression-gate
regression-gate:  ## run the regression baseline coupling gate + replay (compares against origin/main)
	bash scripts/ci/regression-pr-gate.sh

.PHONY: test
test: clean test-core test-ref test-executors test-diagnostics test-integration ## run the tests
ifneq ($(COVERAGE),0)
	uv run coverage combine
	uv run coverage report
endif

.PHONY: test-quick
test-quick: clean  ## run all the tests at once
	# Group by file to share module fixtures.
	# Keep the catalog-first order from conftest.py.
	# It doesn't execute each test using the target package as above
	# The resource measurement tests time real work,
	# so they run serially after the parallel workers have finished.
	# A new resource_intensive test has to live under a path listed here.
	uv run \
		pytest tests packages \
		-r a -v --cov-report=term -n $(PYTEST_WORKERS) --dist=loadfile --no-loadscope-reorder \
		-m "not resource_intensive"
	uv run \
		pytest packages/climate-ref-core/tests/integration packages/climate-ref/tests/integration \
		-r a -v \
		-m resource_intensive

# Note on code coverage and testing:
# If you want to debug what is going on with coverage, we have found
# that adding COVERAGE_DEBUG=trace to the front of the below command
# can be very helpful as it shows you if coverage is tracking the coverage
# of all of the expected files or not.

.PHONY: docs
docs:  ## build the docs
	uv run mkdocs build

.PHONY: docs-strict
docs-strict:  ## build the docs strictly (e.g. raise an error on warnings, this most closely mirrors what we do in the CI)
	uv run mkdocs build --strict

.PHONY: docs-serve
docs-serve: ## serve the docs locally to http://localhost:8001
	uv run mkdocs serve -a localhost:8001

.PHONY: changelog-draft
changelog-draft:  ## compile a draft of the next changelog
	uv run towncrier build --draft

.PHONY: licence-check
licence-check:  ## Check that licences of the dependencies are suitable
	uv export --no-dev > $(TEMP_FILE)
	uv run liccheck -r $(TEMP_FILE) -R licence-check.txt
	rm -f $(TEMP_FILE)

.PHONY: virtual-environment
virtual-environment:  ## update virtual environment, create a new one if it doesn't already exist
	uv sync
	uv run pre-commit install

.PHONY: fetch-test-data
fetch-test-data:  ## Download any data needed by the test suite
	uv run ref datasets fetch-sample-data
	uv run ref datasets fetch-data --registry ilamb-test

.PHONY: fetch-ref-data
fetch-ref-data:  ## Download reference data needed by providers and (temporarily) not in obs4mips
	uv run ref datasets fetch-data --registry esmvaltool
	uv run ref datasets fetch-data --registry ilamb
	uv run ref datasets fetch-data --registry iomb

.PHONY: update-sample-data-registry
update-sample-data-registry:  ## Update the sample data registry
	curl --output packages/climate-ref/src/climate_ref/dataset_registry/sample_data.txt https://raw.githubusercontent.com/Climate-REF/ref-sample-data/refs/heads/main/registry.txt
