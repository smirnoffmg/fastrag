PORT ?= 8000

.PHONY: models serve index health

models:
	uv run --env-file .env fastrag models

serve:
	uv run --env-file .env fastrag serve

index:
	curl -s -X POST localhost:$(PORT)/index; echo

health:
	curl -s localhost:$(PORT)/health; echo
