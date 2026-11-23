.PHONY: manifest masks baselines test

manifest:
	python scripts/01_build_manifest.py

masks:
	python scripts/03_labelme_to_masks.py

baselines:
	python scripts/04_run_baseline.py --method hsv --split val
	python scripts/04_run_baseline.py --method lab --split val
	python scripts/04_run_baseline.py --method otsu --split val
	python scripts/04_run_baseline.py --method adaptive --split val
	python scripts/04_run_baseline.py --method random_forest --split val

test:
	python -m pytest tests
