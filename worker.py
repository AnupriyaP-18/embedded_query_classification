from temporalio.worker import Worker
from temporalio.client import Client
from workflows import (
    
    DispatcherWorkflow
    
)
import activities  # Assuming your activities are defined here

async def main():
    client = await Client.connect("localhost:7233")

    worker = Worker(
        client,
        task_queue="restaurant-recommendation-task-queue",
        workflows=[
            
            DispatcherWorkflow
        ],
        activities=[
            activities.query_classification,
            activities.classify_location_mode,
        ],
    )
    await worker.run()

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
