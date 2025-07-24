# AI Travel & Restaurant Assistant

This project is an AI-powered assistant for classifying travel and restaurant queries, built with Streamlit and Temporal workflows. It uses machine learning to classify user queries and determine if a restaurant search is city-based or 'near me'.

## Features
- Classifies user queries into categories (itinerary, restaurant, POI, etc.)
- Determines if restaurant queries are city-based or near-me
- Streamlit web interface for user interaction
- Temporal workflows for orchestration

## Setup Instructions

### 1. Clone the Repository
```
git clone <your-repo-url>
cd restaurant - Copy
```

### 2. Install Python Dependencies
It is recommended to use a virtual environment:
```
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Set Up Environment Variables
Create a `.env` file in the project root (or set environment variables in your system):
```
# .env
# (Optional) Add any required environment variables here
# Example: GOOGLE_API_KEY=your_google_api_key
```

### 4. Start Temporal Server (Required)
You need a running Temporal server. The easiest way is via Docker:
```
docker run --rm -d -p 7233:7233 --name temporal \
  temporalio/auto-setup:latest
```

### 5. Start the Worker
In one terminal, run:
```
python worker.py
```

### 6. Launch the Streamlit App
In another terminal, run:
```
streamlit run streamlit_app.py
```

The app will be available at [http://localhost:8501](http://localhost:8501).

## File Overview
- `activities.py`: ML activities for query classification
- `workflows.py`: Temporal workflow definitions
- `worker.py`: Registers activities and workflows with Temporal
- `streamlit_app.py`: Streamlit web UI
- `prompts.yaml`: Prompt and example data for classification
- `requirements.txt`: Python dependencies

## Notes
- The current version only supports query classification and location mode classification. Recommendation and search activities have been removed.
- Make sure to have the required models downloaded for `sentence-transformers` (the first run will download them automatically).
- If you want to use Google Places or LLM features in the future, set the appropriate API keys in your `.env` file.

## Troubleshooting
- If you see errors about missing models, ensure you have internet access for the first run.
- If Temporal is not running, the worker and app will not function.

---

Enjoy your AI-powered travel and restaurant assistant! 