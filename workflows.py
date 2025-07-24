from temporalio import workflow
from typing import Dict
import datetime

with workflow.unsafe.imports_passed_through():
    import activities

@workflow.defn
class DispatcherWorkflow:
    @workflow.run
    async def run(self, query: str, profile: Dict, history: Dict, location: str = "", restaurant_data: Dict = None) -> str:
        # Classify query
        query_type = await workflow.execute_activity(
            activities.query_classification,
            query,
            schedule_to_close_timeout=datetime.timedelta(seconds=10)
        )
        workflow.logger.info(f"Query classified as: {query_type}")

        # Only dispatch to stubs for now, as all recommendation activities are removed
        if query_type == "Multi-Day Itinerary":
            result = f"[Stub] Multi-Day Itinerary for: {query}"
        elif query_type == "Day Itinerary":
            result = f"[Stub] Day Itinerary for: {query}"
        elif query_type == "Restaurant Recommendation":
            # Use the new classifier to determine city-based or near-me
            location_mode = await workflow.execute_activity(
                activities.classify_location_mode,
                query,
                schedule_to_close_timeout=datetime.timedelta(seconds=10)
            )
            workflow.logger.info(f"Location mode classified as: {location_mode}")
            result = f"[Stub] Restaurant Recommendation ({location_mode}) for: {query}"
        elif query_type == "POI Related":
            result = f"[Stub] POI Related for: {query}"
        else:
            result = f"[Stub] Other for: {query}"
        return result
