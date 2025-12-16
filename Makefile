.PHONY: install run api batch gradio

PYTHON ?= python
UVICORN ?= uvicorn

install:
	pip install -r requirements.txt

run:
	$(UVICORN) api:app --reload --port 5000

batch:
	$(PYTHON) main.py

gradio:
	$(PYTHON) src\app\app.py
