# Query Classification & Location Mode Activities: Documentation

## Overview
This document explains how the `query_classification` and `classify_location_mode` activities in `activities.py` work, and why using SBERT embeddings with SVM/Logistic Regression classifiers is advantageous over direct LLM calls for these tasks.

---

## `query_classification(query: str) -> str`

### Purpose
Classifies a user’s query into one of several travel-related categories, such as:
- Multi-Day Itinerary
- Day Itinerary
- Restaurant Recommendation
- POI (Point of Interest) Related
- Other

### How It Works
1. **Embedding**: The input query is converted into a vector using a pre-trained Sentence-BERT (SBERT) model.
2. **Classification**:
   - The vector is passed to two classifiers: a Support Vector Machine (SVM) and a Logistic Regression model, both trained on example queries for each category.
   - The SVM’s prediction is used as the primary result.
   - The SVM’s confidence (probability) for its top prediction is checked:
     - If confidence > 0.6, the SVM’s label is returned.
     - Otherwise, the Logistic Regression’s prediction is used as a fallback.

### Example Usage
```python
category = await query_classification("Plan a 3-day trip to Paris")
# category might be "Multi-Day Itinerary"
```

### Typical Categories
- "Multi-Day Itinerary"
- "Day Itinerary"
- "Restaurant Recommendation"
- "POI Related"
- "Other"

---

## `classify_location_mode(query: str) -> str`

### Purpose
Determines whether a restaurant-related query is about a specific city or is a "near me" (proximity-based) request.

### How It Works
1. **Embedding**: The input query is embedded using the same SBERT model.
2. **Classification**:
   - The vector is passed to an SVM classifier trained on example queries labeled as either "city" or "near_me".
   - The SVM’s prediction and confidence are checked:
     - If confidence > 0.6, the SVM’s label is returned.
     - Otherwise, the SVM’s prediction is used (fallback is the same as primary here).

### Example Usage
```python
mode = await classify_location_mode("Best Italian restaurants in Paris")
# mode == "city"

mode = await classify_location_mode("Restaurants near me")
# mode == "near_me"
```

### Possible Outputs
- "city" (query is about a specific city or location)
- "near_me" (query is about places close to the user’s current location)

---

## Why Use SBERT + SVM/Logistic Regression Instead of an LLM Call?

### 1. **Speed and Efficiency**
- **SBERT + SVM/Logistic Regression**: These models are lightweight and run locally or on a small server, providing instant responses (milliseconds).
- **LLM Call**: Large Language Models (like OpenAI GPT) are much slower, especially when accessed via API, due to network latency and model size.

### 2. **Cost**
- **SBERT + SVM/Logistic Regression**: Once set up, there are no per-query costs. You only pay for the initial model download and minimal compute.
- **LLM Call**: Each API call incurs a cost, which can add up quickly for high-traffic applications.

### 3. **Determinism and Consistency**
- **SBERT + SVM/Logistic Regression**: Given the same input, the output is always the same, making it reliable for automation and downstream logic.
- **LLM Call**: LLMs can be non-deterministic, sometimes giving different answers to the same input, especially if temperature is set above zero.

### 4. **Simplicity for Classification**
- **SBERT + SVM/Logistic Regression**: These models are specifically trained for classification tasks, making them more accurate and robust for this use-case (e.g., distinguishing between "restaurant recommendation" and "day itinerary").
- **LLM Call**: LLMs are generalists. They can classify, but may overcomplicate simple tasks, and require careful prompt engineering to get consistent, structured outputs.

### 5. **No Dependency on External Services**
- **SBERT + SVM/Logistic Regression**: Everything runs locally, so there’s no dependency on external APIs or internet connectivity.
- **LLM Call**: Requires internet access and a working API key, and is subject to rate limits and outages.

### 6. **Privacy**
- **SBERT + SVM/Logistic Regression**: User queries never leave your infrastructure, which is important for privacy and compliance.
- **LLM Call**: User data is sent to a third-party service, which may not be acceptable for sensitive applications.

---

## When to Use LLMs Instead
- For open-ended, generative tasks (e.g., writing a travel story, generating a custom itinerary, answering complex questions).
- When you need nuanced understanding or creativity beyond simple classification.

---

## Summary Table

| Aspect         | SBERT + SVM/LogReg         | LLM Call (e.g., GPT)         |
|----------------|----------------------------|------------------------------|
| Speed          | Very fast (ms)             | Slower (network + compute)   |
| Cost           | Free after setup           | Pay-per-call                 |
| Consistency    | Deterministic              | Can be variable              |
| Accuracy       | High for classification    | Good, but may need prompt tuning |
| Privacy        | Local, private             | Data sent to 3rd party       |
| Use-case fit   | Classification             | Generation, complex reasoning|

---

## Summary Table of Activities

| Activity                  | Input         | Output         | Description                                      |
|---------------------------|--------------|----------------|--------------------------------------------------|
| `query_classification`    | query (str)  | category (str) | Classifies query into travel/food-related types  |
| `classify_location_mode`  | query (str)  | mode (str)     | Distinguishes between city-based and near-me     |

---

**In summary:**  
For simple, well-defined classification tasks like those handled by `query_classification` and `classify_location_mode`, SBERT + SVM/Logistic Regression is faster, cheaper, more consistent, and more private than using an LLM call. 