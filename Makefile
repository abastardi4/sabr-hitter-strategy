PYTHON ?= python
RUN_ID ?= strategy-v7
export PYTHONPATH := src

.PHONY: test lint reproduce-small results report check benchmark
test:
	$(PYTHON) -m unittest discover -s tests -v
lint:
	$(PYTHON) -m ruff check src scripts tests
	$(PYTHON) -m ruff format --check src scripts tests
reproduce-small:
	$(PYTHON) -m sabr_strategy.example
results:
	@test "$(origin RUN_ID)" != "file" || { echo 'Choose an unused run ID, e.g. make results RUN_ID=local-01'; exit 2; }
	$(PYTHON) -m sabr_strategy run --run-id "$(RUN_ID)"
report:
	$(PYTHON) -m sabr_strategy render --run-id $(RUN_ID)
check:
	$(PYTHON) scripts/check_explainer.py
	$(PYTHON) -m sabr_strategy validate --run-id $(RUN_ID)
	$(PYTHON) -m sabr_strategy check
benchmark:
	$(PYTHON) -m sabr_strategy case --rebuild
