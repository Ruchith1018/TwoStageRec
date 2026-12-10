CATEGORY ?= Musical_Instruments
DATA_CFG = configs/data/amazon2023_$(CATEGORY).yaml

.PHONY: install data test eval

install:
	pip install -e ".[dev]"

data:
	python scripts/prepare_data.py --config $(DATA_CFG)

test:
	python -m pytest -q

eval:
	python scripts/run_baselines.py --config $(DATA_CFG)
