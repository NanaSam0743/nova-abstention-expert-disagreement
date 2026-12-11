PY ?= python3

smoke:
	cd pipeline && $(PY) smoke_test.py

tables:
	cd pipeline && $(PY) reproduce_tables.py

checksums:
	cd pipeline && $(PY) verify_checksums.py

data-info:
	$(PY) pipeline/download_data.py

# Reproducing the analyses needs the source datasets in the project layout
# described in REPRODUCTION_MAP.md.
full:
	@echo "See REPRODUCTION_MAP.md: place data, then run the scripts in the dependency order documented there; scripts 23-24 run from packaged CSVs."
