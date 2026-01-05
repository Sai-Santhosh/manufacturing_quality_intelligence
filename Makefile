.PHONY: venv install test train sample-serve

venv:
	python -m venv .venv

install:
	pip install -r requirements.txt

test:
	PYTHONPATH=src pytest -q

train:
	python src/scripts/train.py --config configs/config.sample.yaml

sample-serve:
	python src/scripts/serve.py --config configs/config.sample.yaml
