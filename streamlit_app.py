import streamlit as st
import os
import json
import asyncio
from temporalio.client import Client
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

st.set_page_config(page_title="AI Travel & Restaurant Assistant", layout="centered")
st.title("AI Travel & Restaurant Assistant")

# Sidebar: Profile and History
st.sidebar.header("User Profile")
name = st.sidebar.text_input("Name", value="")
preferences = st.sidebar.text_area("General Preferences (e.g., interests, travel style)", value="")

if 'history' not in st.session_state:
    st.session_state['history'] = []

st.sidebar.subheader("Session History")
for h in st.session_state['history']:
    st.sidebar.write(h)

st.header("Ask for Recommendations or Itineraries")
query = st.text_input("Enter your query (e.g., 'Where should I eat in Paris?' or 'Plan a 3-day trip to Japan'):")
location = st.text_input("Location (optional, for 'near me' or city-based queries):", value="")

ax_distance_km = st.number_input("Maximum distance from you (km):", min_value=0, max_value=100, value=0, help="0 means no distance filter")



# Restaurant-specific inputs (shown when query seems restaurant-related)

    
    # Cuisine preferences
cuisine_options = [
    "Italian", "Japanese", "Chinese", "Indian", "Mexican", "Thai", "French", 
    "American", "Mediterranean", "Greek", "Spanish", "Korean", "Vietnamese", 
    "Lebanese", "Turkish", "Moroccan", "Ethiopian", "Brazilian", "Peruvian", "Other"
]
cuisine_preferences = st.multiselect(
    "Cuisine Preferences (select all that apply):",
    cuisine_options,
    default=[]
)

# Dietary preferences
dietary_options = [
    "None", "Vegetarian", "Vegan", "Gluten-Free", "Halal", "Kosher", 
    "Dairy-Free", "Nut-Free", "Low-Carb", "Keto", "Paleo", "Other"
]
dietary_preferences = st.multiselect(
    "Dietary Preferences (select all that apply):",
    dietary_options,
    default=["None"]
)
    
    # Restaurant type preferences
st.write("Restaurant Type Preferences:")
col1, col2 = st.columns(2)
with col1:
    established_percentage = st.slider("Established Restaurants (%)", 0, 100, 75)
with col2:
    new_percentage = st.slider("Newly Opened Spots (%)", 0, 100, 25)

# Number of results
number_of_results = st.slider("Number of restaurants to recommend:", 1, 10, 5)

# Rated restaurants (for future use - could be populated from user history)
rated_restaurants = st.text_area(
    "Previously rated restaurants (optional - format: Restaurant Name, Location, Rating):",
    value="",
    help="Example: Joe's Pizza, New York, 4.5"
)

if st.button("Get AI Recommendation"):
    profile = {"name": name, "preferences": preferences}
    history = {"history": st.session_state['history']}
    st.session_state['history'].append(query)

    # Prepare restaurant-specific data if applicable
    restaurant_data = {}
    
    restaurant_data = {
        "cuisine_preferences": ", ".join(cuisine_preferences) if cuisine_preferences else "Any",
        "dietary_preferences": ", ".join(dietary_preferences) if dietary_preferences else "None",
        "restaurant_preferences": f"Established Restaurants {established_percentage}%, Newly Opened Spots {new_percentage}%",
        "number_of_results": number_of_results,
        "rated_restaurants": rated_restaurants if rated_restaurants else "None"
    }

    async def run_workflow():
        client = await Client.connect("localhost:7233")
        result = await client.execute_workflow(
            "DispatcherWorkflow",
            args=(query, profile, history, location, restaurant_data),
            id=f"dispatcher-workflow-ui",
            task_queue="restaurant-recommendation-task-queue",
        )
        return result

    with st.spinner("Thinking..."):
        result = asyncio.run(run_workflow())
        st.success("AI Recommendation Ready!")
        st.write(result)

st.markdown("""
---
**How it works:**
- The app classifies your query (itinerary, restaurant, POI, etc.) using AI.
- It routes your request to the right workflow (itinerary, restaurant, POI, or other).
- For restaurant queries, it uses Google Places and LLM for personalized recommendations.
- For itineraries and POI, it returns a stub (expandable for future logic).
- No data is stored permanently; all is session-based.
""") 