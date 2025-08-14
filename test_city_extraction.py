#!/usr/bin/env python3

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from activities import city_extractor, classify_location_mode, get_classification_confidence

def test_city_extraction():
    test_query = "lunch options in chantilly, va"
    
    print(f"Testing query: '{test_query}'")
    print("-" * 50)
    
    # Test direct city extraction
    cities = city_extractor.extract_cities(test_query)
    print(f"Direct city extraction: {cities}")
    
    # Test location mode classification
    location_result = classify_location_mode(test_query)
    print(f"Location mode classification: {location_result}")
    
    # Test full classification confidence
    confidence_result = get_classification_confidence(test_query)
    print(f"Full classification: {confidence_result}")

if __name__ == "__main__":
    test_city_extraction() 