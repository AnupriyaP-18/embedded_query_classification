import os
import pickle
import logging
from typing import Dict, List, Optional
from temporalio import activity
from sentence_transformers import SentenceTransformer
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import VotingClassifier
import numpy as np
import yaml
from dotenv import load_dotenv
import re
import torch

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

class ModelManager:
    """Centralized model management with lazy loading"""
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.initialized = False
        return cls._instance
    
    def __init__(self):
        if not self.initialized:
            self.sbert_model = None
            self.classifiers = {}
            self.label_encoders = {}
            self.city_extractor = None
            self.initialized = True
    
    def load_sbert_model(self):
        if self.sbert_model is None:
            try:
                self.sbert_model = SentenceTransformer("./fine_tuned_sbert")
                logger.info("Loaded fine-tuned SBERT model")
            except Exception as e:
                logger.warning(f"Failed to load fine-tuned model: {e}")
                self.sbert_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
                logger.info("Loaded base SBERT model")
        return self.sbert_model
    
    def load_label_encoder(self, name: str):
        if name not in self.label_encoders:
            try:
                with open(f"./fine_tuned_sbert/{name}_label_encoder.pkl", "rb") as f:
                    self.label_encoders[name] = pickle.load(f)
                logger.info(f"Loaded {name} label encoder from file")
            except FileNotFoundError:
                logger.warning(f"Label encoder file not found for {name}, creating from YAML")
                self.label_encoders[name] = self._create_label_encoder_from_yaml(name)
        return self.label_encoders[name]
    
    def _create_label_encoder_from_yaml(self, name: str):
        with open("prompts.yaml", "r", encoding="utf-8") as f:
            prompt_data = yaml.safe_load(f)
        
        if name == "query":
            categories = (
                ["Multi-Day Itinerary"] * len(prompt_data["classification"]["examples"]["multi_day_itinerary"]) +
                ["Day Itinerary"] * len(prompt_data["classification"]["examples"]["day_itinerary"]) +
                ["Restaurant Recommendation"] * len(prompt_data["classification"]["examples"]["restaurant_recommendation"]) +
                ["POI Related"] * len(prompt_data["classification"]["examples"]["poi_related"]) +
                ["Other"] * len(prompt_data["classification"]["examples"]["other"])
            )
        else:
            categories = ["city", "near_me", "unknown"]
        
        label_encoder = LabelEncoder()
        label_encoder.fit(categories)
        return label_encoder

# Initialize model manager
model_manager = ModelManager()

# ------------------------------
# Improved Query Classification
# ------------------------------
class QueryClassifier:
    def __init__(self):
        self.model = None
        self.classifiers = {}
        self.label_encoder = None
        self._initialized = False
    
    def _initialize(self):
        if not self._initialized:
            self.model = model_manager.load_sbert_model()
            self.label_encoder = model_manager.load_label_encoder("query")
            self._train_classifiers()
            self._initialized = True
    
    def _train_classifiers(self):
        with open("prompts.yaml", "r", encoding="utf-8") as f:
            prompt_data = yaml.safe_load(f)
        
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
        
        labels = self.label_encoder.fit_transform(categories)
        embeddings = self.model.encode(prompts, show_progress_bar=False)
        
        svm_classifier = SVC(kernel="linear", probability=True, random_state=42)
        logreg_classifier = LogisticRegression(max_iter=1000, random_state=42)
        
        svm_classifier.fit(embeddings, labels)
        logreg_classifier.fit(embeddings, labels)
        
        self.classifiers['ensemble'] = VotingClassifier([
            ('svm', svm_classifier),
            ('logistic', logreg_classifier)
        ], voting='soft')
        self.classifiers['ensemble'].fit(embeddings, labels)
        
        self.classifiers['svm'] = svm_classifier
        self.classifiers['logistic'] = logreg_classifier
    
    def classify(self, query: str, confidence_threshold: float = 0.6) -> Dict:
        self._initialize()
        
        query_embedding = self.model.encode([query], show_progress_bar=False)
        
        ensemble_pred = self.classifiers['ensemble'].predict(query_embedding)[0]
        ensemble_probs = self.classifiers['ensemble'].predict_proba(query_embedding)[0]
        
        max_prob_idx = np.argmax(ensemble_probs)
        max_confidence = ensemble_probs[max_prob_idx]
        predicted_class = self.label_encoder.inverse_transform([ensemble_pred])[0]
        
        return {
            "prediction": predicted_class,
            "confidence": float(max_confidence),
            "high_confidence": max_confidence > confidence_threshold,
            "all_probabilities": {
                self.label_encoder.inverse_transform([i])[0]: float(prob) 
                for i, prob in enumerate(ensemble_probs)
            }
        }

# ------------------------------
# Enhanced Location Classification
# ------------------------------
class LocationModeClassifier:
    def __init__(self):
        self.model = None
        self.classifier = None
        self.label_encoder = None
        self._initialized = False
        
        self.near_me_patterns = [
            r'\b(near|nearby|close to|around)\s+(me|my\s+location|here|where\s+i\s+am)\b',
            r'\b(my\s+current\s+location|from\s+where\s+i\s+am|within\s+\d+\s+(miles?|km|kilometers?))\b',
            r'\b(restaurants?\s+near\s+me|nearby\s+restaurants?)\b',
            r'\b(restaurants?|cafes?|eateries|places|spots|food)\s+nearby\b',
            r'\bnearby\s+(restaurants?|cafes?|eateries|places|spots|food)\b',
            r'\blocal\s+(restaurants?|cafes?|eateries|bakeries|places|spots|food)\b',
            r'\baround\s+here\b',
            r'\bclose\s*by\b',
            r'\bclosest\b',
            r'\bopen\s+now\s+(near\s+me|nearby)\b',
            r'\bnear\s+me\s+now\b',
            r'\bwithin\s+\d+\s*(minutes?|mins?|min)\b',
            r'\bwalking\s+distance\b'
        ]
        
        self.food_keywords = {
            "food","restaurant","restaurants","diner","diners","bakery","bakeries",
            "cafe","cafes","bar","bars","eat","eating","breakfast","lunch","dinner",
            "brunch","dessert","coffee","tea","spot","spots","place","places"
        }
        self.cuisine_keywords = {
            "thai","indian","mexican","italian","japanese","chinese","korean","vietnamese",
            "greek","mediterranean","french","spanish","turkish","lebanese","ethiopian",
            "brazilian","peruvian","vegan","vegetarian","halal","kosher"
        }
    
    def _initialize(self):
        if not self._initialized:
            self.model = model_manager.load_sbert_model()
            self._train_classifier()
            self._initialized = True
    
    def _train_classifier(self):
        # 1) Try to load a previously trained classifier from disk
        try:
            with open("checkpoints/location_mode/model.pkl", "rb") as f:
                self.classifier = pickle.load(f)
            with open("checkpoints/location_mode/label_encoder.pkl", "rb") as f:
                self.label_encoder = pickle.load(f)
            logger.info("Loaded location mode classifier from checkpoints")
            return
        except FileNotFoundError:
            pass
        except Exception as e:
            logger.warning(f"Failed loading saved location mode classifier: {e}")
        
        # 2) Try to train from Excel if available
        if self._train_from_excel():
            logger.info("Trained location mode classifier from Prompt Library.xlsx")
            return
        
        # 3) Fallback to built-in seed examples
        location_mode_prompts = [
            "Best Italian restaurants in Paris",
            "Where can I eat sushi in Tokyo?",
            "Top pizza places in Manhattan",
            "Recommend a steakhouse in Rome",
            "Lunch options in Hyderabad",
            "Good food in Washington DC",
            "Good vegan food in Berlin",
            "Best cafes in Chantilly, VA",
            "Dinner options in chantilly, va",
            "Lunch spots in Austin, TX",
            "Dinner in Portland, OR",
            "Where can I go to get good pizza in Manhattan?",
            "Where can I go to get sushi in Tokyo?",
            "Where can I go to get vegan food in Berlin?",
            "Where can I go to get steak in Rome?",
            # Near-me examples
            "Restaurants near me",
            "Where can I eat nearby?",
            "Best restaurants nearby",
            "Nearby pizzas",
            "My current location",
            "From where I am",
            "Good food close to my location",
            "Best cafes within 2 miles",
            "Lunch options near my location",
            "What restaurants can I walk to?",
            "Give me restaurants near this address"
        ]
        location_mode_labels = (
            ["city"] * 15 + ["near_me"] * 11
        )
        
        self.label_encoder = LabelEncoder()
        labels = self.label_encoder.fit_transform(location_mode_labels)
        
        embeddings = self.model.encode(location_mode_prompts, show_progress_bar=False)
        
        self.classifier = SVC(kernel="linear", probability=True, random_state=42)
        self.classifier.fit(embeddings, labels)
        
        # Save fallback classifier for reuse
        try:
            os.makedirs("checkpoints/location_mode", exist_ok=True)
            with open("checkpoints/location_mode/model.pkl", "wb") as f:
                pickle.dump(self.classifier, f)
            with open("checkpoints/location_mode/label_encoder.pkl", "wb") as f:
                pickle.dump(self.label_encoder, f)
        except Exception:
            pass
    
    def classify_with_confidence(self, query: str) -> tuple[str, float]:
        self._initialize()
        
        query_lower = query.lower()
        
        # Rule 1: explicit near-me phrases
        for pattern in self.near_me_patterns:
            if re.search(pattern, query_lower):
                return "near_me", 1.0
        
        # Rule 2: heuristic - if mentions food/cuisine but no obvious city/state and no 'near me', treat as near_me intent
        cities_heur = city_extractor.extract_cities(query)
        if not cities_heur:
            if any(word in query_lower for word in self.food_keywords | self.cuisine_keywords):
                return "near_me", 0.7
        
        # ML fallback
        query_embedding = self.model.encode([query], show_progress_bar=False)
        prediction = self.classifier.predict(query_embedding)[0]
        probabilities = self.classifier.predict_proba(query_embedding)[0]
        
        max_confidence = float(np.max(probabilities))
        predicted_class = self.label_encoder.inverse_transform([prediction])[0]
        
        return predicted_class, max_confidence

    def _train_from_excel(self) -> bool:
        try:
            import pandas as pd
        except Exception:
            return False
        
        excel_path = os.path.join(os.getcwd(), "Prompt Library.xlsx")
        if not os.path.exists(excel_path):
            return False
        
        try:
            df = pd.read_excel(excel_path)
            df.columns = [str(c).strip() for c in df.columns]
            if "Prompt" not in df.columns or "Classification" not in df.columns:
                return False
            df = df[~df["Prompt"].astype(str).str.strip().eq("")]
            
            prompts: List[str] = []
            labels_text: List[str] = []
            
            for _, row in df.iterrows():
                prompt_text = str(row["Prompt"]).strip()
                classification_text = str(row["Classification"]).strip().lower()
                if not prompt_text or not classification_text:
                    continue
                
                # Map Excel classification to our labels
                if any(k in classification_text for k in ["nearby", "near me", "near-me", "local"]):
                    label = "near_me"
                elif "city" in classification_text:
                    label = "city"
                elif "other" in classification_text:
                    label = "unknown"
                else:
                    # If it's not explicitly mapped, mark as unknown
                    label = "unknown"
                
                prompts.append(prompt_text)
                labels_text.append(label)
            
            if not prompts:
                return False
            
            self.label_encoder = LabelEncoder()
            labels = self.label_encoder.fit_transform(labels_text)
            embeddings = self.model.encode(prompts, show_progress_bar=False)
            self.classifier = SVC(kernel="linear", probability=True, random_state=42)
            self.classifier.fit(embeddings, labels)
            
            # Save to checkpoint
            os.makedirs("checkpoints/location_mode", exist_ok=True)
            with open("checkpoints/location_mode/model.pkl", "wb") as f:
                pickle.dump(self.classifier, f)
            with open("checkpoints/location_mode/label_encoder.pkl", "wb") as f:
                pickle.dump(self.label_encoder, f)
            return True
        except Exception as e:
            logger.warning(f"Failed training from Excel: {e}")
            return False

# ------------------------------
# Enhanced City Location Extractor
# ------------------------------
class CityLocationExtractor:
    def __init__(self):
        self.generic_terms = {
            "me", "here", "near", "nearby", "local",
            "restaurant", "restaurants", "place", "places", "spot", "spots",
            "area", "location", "locations", "options", "lunch", "dinner"
        }

    def extract_cities(self, text: str) -> List[str]:
        # Prefer explicit "City, State" patterns; fall back to preposition-based patterns
        cities: List[str] = []
        seen: set[str] = set()

        def clean_city_tokens(city_raw: str) -> Optional[str]:
            tokens = [t for t in re.split(r"\s+", city_raw.strip()) if t]
            stopwords = {"in", "at", "to", "from", "near", "around", "within", "the", "of"}
            # Drop leading generic/stopword tokens
            while tokens and tokens[0].lower() in (self.generic_terms | stopwords):
                tokens.pop(0)
            if not tokens:
                return None
            # Remove any stopwords that might be inside
            filtered = [t for t in tokens if t.lower() not in stopwords]
            if not filtered:
                return None
            city = " ".join(filtered)
            # Reject if any token is a generic term
            if any(t.lower() in self.generic_terms for t in filtered):
                return None
            return city.title()

        # 1) Match "City, State" (case-insensitive state). Capture only the last 1–3 tokens before the comma
        city_state_pattern = r"\b([A-Za-z][A-Za-z\-]*(?:\s+[A-Za-z][A-Za-z\-]*){0,2})\s*,\s*([A-Za-z]{2})\b"
        for match in re.findall(city_state_pattern, text, flags=re.IGNORECASE):
            city_part, state_part = match[0], match[1].upper()
            cleaned = clean_city_tokens(city_part)
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                cities.append(f"{cleaned}, {state_part}")

        if cities:
            return cities

        # 2) Match phrases after location prepositions: in/at/near/around/within <city>
        prep_city_pattern = r"\b(?:in|at|near|around|within)\s+([a-zA-Z][a-zA-Z\-]*(?:\s+[a-zA-Z][a-zA-Z\-]*){0,2})\b"
        for city_part in re.findall(prep_city_pattern, text, flags=re.IGNORECASE):
            cleaned = clean_city_tokens(city_part)
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                cities.append(cleaned)

        return cities

    def _find_candidates(self, text: str) -> List[str]:
        pattern = r"\b([a-zA-Z][a-zA-Z\-]*(?:\s+[a-zA-Z][a-zA-Z\-]*){0,3}(?:,\s*[a-zA-Z][a-zA-Z\-]*)?)\b"
        return re.findall(pattern, text, re.UNICODE)

    def _is_valid_location(self, text: str) -> bool:
        if not text:
            return False
        words = text.strip().split()
        if any(w.lower() in self.generic_terms for w in words):
            return False
        if len(words) == 1 and len(words[0]) >= 3:
            return True
        if len(words) >= 2:
            return True
        return False

    def _normalize(self, candidates: List[str]) -> List[str]:
        seen, normed = set(), []
        for c in candidates:
            c = c.strip()
            c_clean = re.sub(r"[^\w\s,]", "", c).strip()
            parts = [p.strip().title() for p in re.split(r"\s|,", c_clean) if p]
            if len(parts) >= 2:
                c_norm = f"{parts[0]}, {' '.join(parts[1:])}"
            else:
                c_norm = parts[0]
            if c_norm and c_norm not in seen:
                seen.add(c_norm)
                normed.append(c_norm)
        return normed

# Initialize extractors
query_classifier = QueryClassifier()
location_mode_classifier = LocationModeClassifier()
city_extractor = CityLocationExtractor()

# ------------------------------
# Activities with Error Handling
# ------------------------------
@activity.defn
async def query_classification(query: str) -> str:
    try:
        result = query_classifier.classify(query)
        logger.info(f"Query classification: {result}")
        return result["prediction"]
    except Exception as e:
        logger.error(f"Error in query classification: {e}")
        return "Other"

@activity.defn
async def classify_location_mode(query: str) -> dict:
    try:
        label, confidence = location_mode_classifier.classify_with_confidence(query)
        mode = label if confidence >= 0.5 else "unknown"

        # Always extract cities from the query
        cities = city_extractor.extract_cities(query)

        # If we found cities and it's not explicitly a "near_me" query, classify as city-based
        if cities and mode != "near_me":
            mode = "city"
        # If no cities found but it's not near_me, keep as unknown
        elif not cities and mode != "near_me":
            mode = "unknown"

        result = {"mode": mode, "cities": cities}
        logger.info(f"Location mode classification: {result}")
        return result

    except Exception as e:
        logger.error(f"Error in location mode classification: {e}")
        return {"mode": "unknown", "cities": []}

@activity.defn
async def get_classification_confidence(query: str) -> dict:
    try:
        query_result = query_classifier.classify(query)
        location_mode, conf = location_mode_classifier.classify_with_confidence(query)
        
        # Always extract cities from the query
        cities = city_extractor.extract_cities(query)
        
        # Update location mode based on found cities
        if cities and location_mode != "near_me":
            location_mode = "city"
        
        return {
            "query_classification": query_result,
            "location_mode": location_mode,
            "cities": cities,
            "timestamp": str(np.datetime64('now'))
        }
    except Exception as e:
        logger.error(f"Error getting classification confidence: {e}")
        return {"error": str(e)}
