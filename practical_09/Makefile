.PHONY: help dev run backend frontend build prod install test graph

ifeq ($(OS),Windows_NT)
PYTHON := ..\.venv\Scripts\python.exe
UVICORN := ..\.venv\Scripts\uvicorn.exe
else
PYTHON := ../.venv/bin/python
UVICORN := ../.venv/bin/uvicorn
endif

.DEFAULT_GOAL := help

help:
	@echo Available targets:
	@echo   make dev       - Run both backend (port 8000) and frontend (port 5173) together
	@echo   make run       - Alias for make dev
	@echo   make backend   - Run FastAPI backend only (port 8000)
	@echo   make frontend  - Run Vite React frontend only (port 5173)
	@echo   make build     - Build production frontend bundle
	@echo   make prod      - Build frontend and serve both API + UI from FastAPI (port 8000)
	@echo   make install   - Install Python and frontend dependencies
	@echo   make test      - Run pytest test suite
	@echo   make graph     - Generate Mermaid diagrams for all LangGraphs

dev:
	$(MAKE) -j2 backend frontend

run: dev

backend:
	$(UVICORN) app.main:app --reload --port 8000

frontend:
	npm --prefix frontend run dev

build:
	npm --prefix frontend run build

prod: build
	$(UVICORN) app.main:app --port 8000

install:
	$(PYTHON) -m pip install -r requirements.txt
	npm --prefix frontend install

test:
	$(PYTHON) -m pytest -v tests

graph:
	$(PYTHON) scripts/visualize_graph.py --update-readme
