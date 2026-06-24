import asyncio

from app.agent_runtime_app import agent_runtime


async def run_integration_test():
    prompt = (
        "I need a quantitative analysis on AAPL. Fetch the last 1 month of historical data, "
        "run a 5-day ARIMA forecast on the closing prices, and provide a mathematical "
        "executive summary of the projected trend."
    )

    print("[START] Triggering Lead Quant Orchestrator...")

    # Run setup
    agent_runtime.set_up()

    print("\n" + "="*50)
    print("RUNNING TURN 1: QUANTITATIVE ANALYSIS")
    print("="*50)

    session_id = "quant-test-session-123"

    async for event in agent_runtime.async_stream_query(message=prompt, user_id="test", session_id=session_id):
        # Import inside loop to make sure it's loaded
        from google.adk.events.event import Event
        ev = Event.model_validate(event)
        if ev.content and ev.content.parts:
            for part in ev.content.parts:
                if part.text:
                    print(part.text, end="", flush=True)
    print("\n" + "="*50)
    print("TURN 1 COMPLETED")
    print("="*50)

    print("\n" + "="*50)
    print("RUNNING TURN 2: MEMORY RECALL (WITHOUT TOOLS)")
    print("="*50)

    follow_up = "What ticker did I query, and what was the projected return percentage?"
    async for event in agent_runtime.async_stream_query(message=follow_up, user_id="test", session_id=session_id):
        from google.adk.events.event import Event
        ev = Event.model_validate(event)
        if ev.content and ev.content.parts:
            for part in ev.content.parts:
                if part.text:
                    print(part.text, end="", flush=True)
    print("\n" + "="*50)
    print("TURN 2 COMPLETED")
    print("="*50)

if __name__ == "__main__":
    asyncio.run(run_integration_test())
