.PHONY: help install lint test download extract build-dataset train evaluate demo publish-hf publish-gh clean

help:            ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install:         ## Install all dependencies (uv)
	uv sync --all-extras

lint:            ## Run the ruff linter
	uv run ruff check src tests

test:            ## Run the test suite
	uv run pytest -q

download:        ## Download every registered dataset
	uv run arsl download --source all

extract:         ## Extract MediaPipe landmarks from every dataset
	uv run arsl extract --source all --workers 2

build-dataset:   ## Unify landmarks into one training dataset
	uv run arsl build-dataset

train:           ## Train the landmark classifier
	uv run arsl train

evaluate:        ## Evaluate the trained model on the test split
	uv run arsl evaluate

demo:            ## Run real-time translation from the webcam (ONNX)
	uv run arsl demo --source 0 --onnx

publish-hf:      ## Publish dataset + model to Hugging Face
	uv run arsl publish-hf

publish-gh:      ## Publish this repository to GitHub
	uv run arsl publish-gh

clean:           ## Remove caches and generated artifacts
	rm -rf .pytest_cache .ruff_cache dist build **/__pycache__
