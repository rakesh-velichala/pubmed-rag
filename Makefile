.PHONY: install ingest ingest-quick embed serve ui evaluate test clean

# Install all dependencies
install:
	pip install -r requirements.txt

# Full ingestion: load all data, chunk, embed, and index
ingest:
	python -m scripts.ingest

# Quick ingestion: labeled subset only (~1K docs)
ingest-quick:
	python -m scripts.ingest --labeled-only

# Start the FastAPI backend
serve:
	uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# Start the Streamlit UI
ui:
	streamlit run ui/app.py

# Run RAGAS evaluation
evaluate:
	python -m scripts.evaluate

# Interactive CLI
cli:
	python -m scripts.query_cli

# Run tests
test:
	pytest tests/ -v

# Clean generated data
clean:
	rm -rf data/processed/* data/index/* data/logs/*
