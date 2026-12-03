PYTHON ?= .venv/bin/python

.PHONY: setup data train train-ombudsman train-external train-external-proxy train-archive audit-claim-status score score-archive test all

setup:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) -m src.generate_data

train:
	$(PYTHON) -m src.run_pipeline

train-ombudsman:
	$(PYTHON) -m src.train_text --csv data/synthetic/claims.csv
	$(PYTHON) -m src.train_structured --csv data/synthetic/claims.csv
	$(PYTHON) -m src.evaluate

train-external:
	$(PYTHON) -m src.prepare_external_dataset
	$(PYTHON) -m src.train_text --csv data/external/claims_labeled.csv
	$(PYTHON) -m src.train_structured --csv data/external/claims_labeled.csv
	$(PYTHON) -m src.evaluate

train-external-proxy:
	$(PYTHON) -m src.prepare_external_dataset --label-source irdai_proxy
	$(PYTHON) -m src.train_text --csv data/external/claims_proxy_labeled.csv --text-source legacy
	$(PYTHON) -m src.train_structured --csv data/external/claims_proxy_labeled.csv --feature-set legacy
	$(PYTHON) -m src.evaluate

train-archive:
	$(PYTHON) -m src.train_archive

audit-claim-status:
	$(PYTHON) -m src.audit_claim_status

score:
	$(PYTHON) -m src.score --claim data/sample_claim.json

score-archive:
	$(PYTHON) -m src.score_archive --claim data/archive/sample_claim.json --explain

test:
	$(PYTHON) -m unittest discover -s tests

all: setup train test
