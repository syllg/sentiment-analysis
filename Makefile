.PHONY: install run api batch gradio

PYTHON ?= python
UVICORN ?= uvicorn

install:
	pip install -r requirements.txt

run: api

api:
	$(UVICORN) api:app --reload

batch:
	$(PYTHON) main.py

gradio:
	$(PYTHON) src\app\app.py
