RUFF := uvx ruff@0.17.7
UV_RUN := uv run --frozen --quiet

.PHONY: check check-full fix

## check: the fast hermetic gate (CI runs exactly this): frozen files, lint, format, tests without data/ or network
check:
	@$(UV_RUN) python -m tools.frozen all
	@$(RUFF) check --quiet .
	@$(RUFF) format --check --quiet .
	@$(UV_RUN) pytest -q --disable-warnings -p no:cacheprovider -m "not data and not network"

## check-full: check plus the tests that read data/ (bootstrap it first), with gridfc kept offline
check-full: check
	@GRIDFC_OFFLINE=1 $(UV_RUN) pytest -q --disable-warnings -p no:cacheprovider -m "data and not network"

## fix: apply ruff's lint fixes and formatting (never touches the frozen gridfc/ and gridfc_intraday/)
fix:
	@$(RUFF) check --fix --quiet .
	@$(RUFF) format --quiet .
