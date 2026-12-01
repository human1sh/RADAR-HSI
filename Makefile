PYTHON ?= /home/maverick/miniconda3/bin/python
CONFIG ?= configs/default.yaml
AOI ?= andaman_malacca

.PHONY: help download ingest radar spectral transformer onnx eval aoi all docs test clean

help:
	@echo "RADAR-HSI Pipeline Targets (via main.py):"
	@echo "  make download    - Download verified ISRO EOS-04 & EOS-06 granules from Bhoonidhi"
	@echo "  make ingest      - Co-register SAR & OCM-3 to UTM, build ocean mask & 5x5 splits"
	@echo "  make radar       - Run Dual-Pol CFAR, Vessel CNN & SAR-AIS dark-vessel correlation"
	@echo "  make spectral    - Run Continuum Removal, Unmixing (VCA/AE) & RX/ACE anomaly gate"
	@echo "  make transformer - Train Spectral-Spatial Transformer & top-K band selector"
	@echo "  make onnx        - Export FP32/INT8 ONNX models & run CPU latency/drift guardrail"
	@echo "  make eval        - Generate publication figures, GeoJSON/GeoTIFFs & Markdown reports"
	@echo "  make aoi         - Run zero-shot inference on held-out AOI (AOI=andaman_malacca)"
	@echo "  make all         - Execute full end-to-end pipeline"
	@echo "  make test        - Run self-contained pytest unit suite"

download:
	$(PYTHON) main.py download --config $(CONFIG)

ingest:
	$(PYTHON) main.py ingest --config $(CONFIG)

radar:
	$(PYTHON) main.py radar --config $(CONFIG)

spectral:
	$(PYTHON) main.py spectral --config $(CONFIG)

transformer:
	$(PYTHON) main.py transformer --config $(CONFIG)

onnx:
	$(PYTHON) main.py onnx --config $(CONFIG)

eval:
	$(PYTHON) main.py eval --config $(CONFIG)

aoi:
	$(PYTHON) main.py aoi --name $(AOI) --config $(CONFIG)

all:
	$(PYTHON) main.py all --config $(CONFIG)

docs:
	cd docs/feynman_guide && pdflatex -interaction=nonstopmode -halt-on-error RADAR_HSI_Feynman_Guide.tex && pdflatex -interaction=nonstopmode -halt-on-error RADAR_HSI_Feynman_Guide.tex
	cd docs/first_principles_guide && pdflatex -interaction=nonstopmode -halt-on-error RADAR_HSI_First_Principles_Guide.tex && pdflatex -interaction=nonstopmode -halt-on-error RADAR_HSI_First_Principles_Guide.tex

test:
	$(PYTHON) -m pytest

clean:
	rm -rf .pytest_cache src/__pycache__ tests/__pycache__
