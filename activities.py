# activities.py
import os
from temporalio import activity
from sentence_transformers import SentenceTransformer
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import numpy as np
import yaml
from dotenv import load_dotenv

load_dotenv()

with open("prompts.yaml", "r", encoding="utf-8") as f:
    prompt_data = yaml.safe_load(f)

# Use loaded classification examples
prompts = (
    prompt_data["classification"]["examples"]["multi_day_itinerary"] +
    prompt_data["classification"]["examples"]["day_itinerary"] +
    prompt_data["classification"]["examples"]["restaurant_recommendation"] +
    prompt_data["classification"]["examples"]["poi_related"] +
    prompt_data["classification"]["examples"]["other"]
)
categories = (
    ["Multi-Day Itinerary"] * len(prompt_data["classification"]["examples"]["multi_day_itinerary"]) +
    ["Day Itinerary"] * len(prompt_data["classification"]["examples"]["day_itinerary"]) +
    ["Restaurant Recommendation"] * len(prompt_data["classification"]["examples"]["restaurant_recommendation"]) +
    ["POI Related"] * len(prompt_data["classification"]["examples"]["poi_related"]) +
    ["Other"] * len(prompt_data["classification"]["examples"]["other"])
)
# Encode labels
label_encoder = LabelEncoder()
labels = label_encoder.fit_transform(categories)
# Load SBERT model
sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
# Generate embeddings for training data
embeddings = sbert_model.encode(prompts)
# Train SVM classifier
svm_classifier = SVC(kernel="linear", probability=True)
svm_classifier.fit(embeddings, labels)
# Train Logistic Regression classifier
logreg_classifier = LogisticRegression(max_iter=1000)
logreg_classifier.fit(embeddings, labels)

# Add training data for city-based vs near-me queries
location_mode_prompts = [
    # City-based
    "Best Italian restaurants in Paris",
    "Where can I eat sushi in Tokyo?",
    "Top pizza places in Manhattan",
    "Recommend a steakhouse in Rome",
    "Good vegan food in Berlin",
    "Where can I go to get good pizza in Manhattan?",
    "Where can I go to get sushi in Tokyo?",
    "Where can I go to get vegan food in Berlin?",
    "Where can I go to get steak in Rome?",
    # Near-me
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
# Encode labels
location_mode_label_encoder = LabelEncoder()
location_mode_labels_encoded = location_mode_label_encoder.fit_transform(location_mode_labels)
# Generate embeddings
location_mode_embeddings = sbert_model.encode(location_mode_prompts)
# Train SVM classifier
location_mode_svm = SVC(kernel="linear", probability=True)
location_mode_svm.fit(location_mode_embeddings, location_mode_labels_encoded)

@activity.defn
async def query_classification(query: str) -> str:
    # Use SBERT to embed the query
    query_embedding = sbert_model.encode([query])
    # Predict with SVM
    svm_pred = label_encoder.inverse_transform(svm_classifier.predict(query_embedding))[0]
    # Predict with Logistic Regression
    logreg_pred = label_encoder.inverse_transform(logreg_classifier.predict(query_embedding))[0]
    # (Optional) Use SVM as primary, fallback to logreg if confidence is low
    svm_probs = svm_classifier.predict_proba(query_embedding)[0]
    top_idx = np.argmax(svm_probs)
    top_conf = svm_probs[top_idx]
    top_label = label_encoder.inverse_transform([top_idx])[0]
    # If SVM confidence is high, use it; else fallback to logreg
    if top_conf > 0.6:
        return top_label
    else:
        return logreg_pred

@activity.defn
async def classify_location_mode(query: str) -> str:
    """
    Classify if the query is city-based or near-me.
    Returns 'city' or 'near_me'.
    """
    query_embedding = sbert_model.encode([query])
    svm_pred = location_mode_label_encoder.inverse_transform(location_mode_svm.predict(query_embedding))[0]
    svm_probs = location_mode_svm.predict_proba(query_embedding)[0]
    top_idx = np.argmax(svm_probs)
    top_conf = svm_probs[top_idx]
    top_label = location_mode_label_encoder.inverse_transform([top_idx])[0]
    # Use SVM if confident, else fallback to SVM prediction
    if top_conf > 0.6:
        return top_label
    else:
        return svm_pred


