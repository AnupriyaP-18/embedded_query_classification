# Setup Guide: Implementing `query_classification` and `classify_location_mode`

This guide explains how to set up and use the `query_classification` and `classify_location_mode` activities in your project.

---

## 1. Install Required Dependencies

You need the following Python packages:
- `temporalio`
- `sentence-transformers`
- `scikit-learn`
- `numpy`
- `pyyaml`
- `python-dotenv`
- `requests`

Install them using pip:

```bash
pip install temporalio sentence-transformers scikit-learn numpy pyyaml python-dotenv requests
```

---

## 2. Download the SBERT Model

The code uses the `all-MiniLM-L6-v2` model from Sentence Transformers. This will be automatically downloaded the first time you run the code:

```python
from sentence_transformers import SentenceTransformer
sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
```

No manual download is required.

---

## 3. Set Up Environment Variables

The Google Places API is used in related activities. Set your API key in a `.env` file in your project root:

```
GOOGLE_API_KEY=your_google_places_api_key_here
```

Install `python-dotenv` if you haven't already, so the code can load this file automatically.

---

## 4. Prepare Training Data

The classification examples are loaded from a `prompts.yaml` file. Make sure your `prompts.yaml` contains the following structure:

```yaml
classification:
  examples:
    multi_day_itinerary:
      - "I am planning a 3-day trip to New York with family."
      # ... more examples
    day_itinerary:
      - "Plan a day trip in San Francisco."
      # ... more examples
    restaurant_recommendation:
      - "Where should I eat in Paris?"
      # ... more examples
    poi_related:
      - "Must-see places in Paris?"
      # ... more examples
    other:
      - "Hello."
      # ... more examples
```

### Training Data for `classify_location_mode`

Add the following training data directly in your code or as part of your configuration for the location mode classifier:

```python
# City-based queries
location_mode_prompts = [
    "Best Italian restaurants in Paris",
    "Where can I eat sushi in Tokyo?",
    "Top pizza places in Manhattan",
    "Recommend a steakhouse in Rome",
    "Good vegan food in Berlin",
    "Where can I go to get good pizza in Manhattan?",
    "Where can I go to get sushi in Tokyo?",
    "Where can I go to get vegan food in Berlin?",
    "Where can I go to get steak in Rome?",
    # Near-me queries
    "Restaurants near me",
    "Where can I eat nearby?",
    "Good food close to my location",
    "Best cafes within 2 miles",
    "Lunch options near 10001"
]
location_mode_labels = [
    "city", "city", "city", "city", "city",
    "city", "city", "city", "city",
    "near_me", "near_me", "near_me", "near_me", "near_me"
]
```

You can expand these lists with more examples to improve accuracy.

---

## 5. Code Integration

- Import the activities in your workflow or application:

```python
from activities import query_classification, classify_location_mode
```

- Use them as async activities (e.g., with Temporal or directly with `await`):

```python
category = await query_classification("Plan a 3-day trip to Paris")
mode = await classify_location_mode("Restaurants near me")
```

---

## 6. Activity Skeletons

Below are minimal code skeletons for both activities:

```python
# activities.py
from temporalio import activity
from sentence_transformers import SentenceTransformer
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder

# Load model and training data
sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
# ... (load prompts and labels as shown above)

@activity.defn
async def query_classification(query: str) -> str:
    # Embed the query
    query_embedding = sbert_model.encode([query])
    # Predict category
    # ... (use classifier to predict and return label)
    return "predicted_category"

@activity.defn
async def classify_location_mode(query: str) -> str:
    # Embed the query
    query_embedding = sbert_model.encode([query])
    # Predict location mode
    # ... (use classifier to predict and return label)
    return "city"  # or "near_me"
```

---

## 7. (Optional) Customization

- **Add more training examples** to `prompts.yaml` and `location_mode_prompts` to improve classification accuracy.
- **Adjust confidence thresholds** in the code if you want stricter or looser classification.
- **Retrain classifiers** if you change the categories or add new ones (the code does this automatically at startup).

---

## 8. Troubleshooting

- **Model download issues**: Ensure you have internet access the first time you run the code.
- **API key errors**: Double-check your `.env` file and that `GOOGLE_API_KEY` is set.
- **Classification errors**: Add more representative examples to your training data.

---

## 9. Example Project Structure

```
restaurant/
  activities.py
  prompts.yaml
  .env
  ...
```

---

You're now ready to use `query_classification` and `classify_location_mode` in your project! 