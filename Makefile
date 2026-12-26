.PHONY: setup lint test run docker-build docker-run docker-run-watch

HF_CACHE ?= $(HOME)/.cache/huggingface
DEVICE ?= auto
BACKEND ?= auto
RUN_ARGS = --backend $(BACKEND) --device $(DEVICE) $(if $(MODEL),--model $(MODEL)) \
           $(if $(MIN),--min-speakers $(MIN)) $(if $(MAX),--max-speakers $(MAX))

setup:
	uv python install 3.11
	uv sync
	pre-commit install

lint:
	uv run ruff check . && uv run black --check .

test:
	uv run pytest -q

run:
	uv run transcribe "$(INPUT)" --output-dir outputs $(RUN_ARGS)

# Container build and run (GPU)
docker-build:
	docker build -t transcriber:gpu .

docker-run:
	docker run --rm --gpus all \
	  -v $(PWD):/app \
	  -v $(HF_CACHE):/root/.cache/huggingface \
	  -e HF_HOME=/root/.cache/huggingface \
	  -e HF_TOKEN=$$HF_TOKEN \
	  -w /app \
	  transcriber:gpu \
	  "uv run transcribe '$(INPUT)' --output-dir /app/outputs $(RUN_ARGS)"

docker-run-watch:
	docker run --rm --gpus all \
	  -v $(PWD):/app \
	  -v $(HF_CACHE):/root/.cache/huggingface \
	  -e HF_HOME=/root/.cache/huggingface \
	  -e HF_TOKEN=$$HF_TOKEN \
	  -w /app \
	  transcriber:gpu \
	  "uv run transcribe audio/ --watch"
