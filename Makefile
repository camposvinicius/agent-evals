.PHONY: install test eval gate eval-claude eval-bedrock gate-all compare mcp check clean

# Bedrock auth: pass your AWS profile/region, e.g.  make gate-all PROFILE=my-profile
PROFILE ?=
REGION ?= us-east-1
AWS_ARGS = --region $(REGION) $(if $(PROFILE),--profile $(PROFILE))

install:
	pip install -e ".[dev]"

test:
	python -m pytest -q

eval:                ## run the eval suite with the deterministic reference policy
	python -m evals.runner --provider reference --out report.json

gate: eval          ## run evals, then fail if any metric regresses
	python -m evals.gate report.json

eval-claude:        ## run against Claude, first-party API (needs ANTHROPIC_API_KEY); pip install ".[anthropic]"
	python -m evals.runner --provider anthropic --llm-judge --out report.claude.json

eval-bedrock:       ## Claude on Bedrock; e.g. make eval-bedrock PROFILE=my-profile
	python -m evals.runner --provider bedrock --llm-judge $(AWS_ARGS) --out report.bedrock.json

gate-all:           ## strict: all models in parallel, exit non-zero if any misses its bar (CI)
	python -m evals.compare $(AWS_ARGS)

compare:            ## informational: same table, always exit 0; e.g. make compare PROFILE=my-profile
	python -m evals.compare $(AWS_ARGS) --no-fail

mcp:                ## serve the catalog tools over MCP (stdio); pip install ".[mcp]"
	python -m agent_evals.mcp_server

check: test gate    ## what CI runs

clean:
	rm -f report.json report.claude.json audit.log
	find . -type d -name __pycache__ -exec rm -rf {} +
