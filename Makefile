.PHONY: manifest masks audit baseline baseline-val baselines tune-classical train-segmented train-color evaluate demo test

manifest:
	python scripts/01_build_manifest.py

masks:
	python scripts/03_labelme_to_masks.py

audit:
	python scripts/02_audit_data.py

baseline-val:
	python scripts/04_run_baseline.py --method random_forest --split val

baseline: baseline-val

baselines:
	python scripts/04_run_baseline.py --method hsv --split val
	python scripts/04_run_baseline.py --method lab --split val
	python scripts/04_run_baseline.py --method otsu --split val
	python scripts/04_run_baseline.py --method adaptive --split val
	python scripts/04_run_baseline.py --method random_forest --split val

tune-classical:
	python scripts/08_tune_classical.py

train-segmented:
	python scripts/05_train_unet.py --input-variant segmented

train-color:
	python scripts/05_train_unet.py --input-variant color --name u2_unet_color

evaluate:
	python scripts/06_evaluate.py --checkpoint "$(CHECKPOINT)" --split "$(SPLIT)"

demo:
	python scripts/07_run_demo.py --checkpoint "$(CHECKPOINT)"

test:
	python -m pytest
