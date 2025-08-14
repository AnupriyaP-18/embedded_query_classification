from temporalio import workflow
from typing import Dict
import datetime

with workflow.unsafe.imports_passed_through():
    import activities

@workflow.defn
class DispatcherWorkflow:
    @workflow.run
    async def run(self, query: str, profile: Dict, history: Dict, location: str = "", restaurant_data: Dict = None) -> str:
        # Classify query type
        query_type = await workflow.execute_activity(
            activities.query_classification,
            query,
            schedule_to_close_timeout=datetime.timedelta(seconds=10)
        )
        workflow.logger.info(f"Query classified as: {query_type}")

        if query_type == "Multi-Day Itinerary":
            result = f"[Stub] Multi-Day Itinerary for: {query}"

        elif query_type == "Day Itinerary":
            result = f"[Stub] Day Itinerary for: {query}"

        elif query_type == "Restaurant Recommendation":
            # Classify city-based or near-me and extract cities
            location_info = await workflow.execute_activity(
                activities.classify_location_mode,
                query,
                schedule_to_close_timeout=datetime.timedelta(seconds=10)
            )
            mode = location_info["mode"]
            cities = location_info.get("cities", [])

            workflow.logger.info(f"Location mode classified as: {mode}, cities: {cities}")

            if mode == "city" and cities:
                city_list = ", ".join(cities)
                result = f"[Stub] Restaurant Recommendation (city: {city_list}) for: {query}"
            elif mode == "city" and not cities:
                # No city found even though classified as 'city'
                result = f"[Stub] Restaurant Recommendation (city: unknown) for: {query}"
            else:
                result = f"[Stub] Restaurant Recommendation ({mode}) for: {query}"

        elif query_type == "POI Related":
            result = f"[Stub] POI Related for: {query}"

        else:
            result = f"[Stub] Other for: {query}"

        return result
