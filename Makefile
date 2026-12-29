.PHONY: data db train api app all clean help

help:             ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' Makefile | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

data:             ## Generate synthetic leads (CSV)
	python src/generate_data.py

db:               ## Rebuild the SQLite warehouse from CSV
	python src/database.py --rebuild

train:            ## Train, compare and select models; write artifacts
	python src/train.py

api:              ## Run the FastAPI scoring service on :8000
	uvicorn api.main:app --port 8000 --reload

app:              ## Run the Streamlit dashboard on :8501
	streamlit run app/dashboard.py

all: data db train  ## Full pipeline: data -> warehouse -> models

clean:            ## Remove generated data and artifacts
	rm -f data/leads.db data/leads.csv data/open_leads.csv
	rm -f models/best_model.joblib models/metadata.json
	rm -f outputs/*
