import asyncio

from dotenv import load_dotenv

load_dotenv()

from google.adk.runners import InMemoryRunner  # noqa: E402
from google.genai import types  # noqa: E402

from app.agent import app  # noqa: E402


async def run():
    runner = InMemoryRunner(app=app)
    session1 = await runner.session_service.create_session(
        app_name=app.name, user_id="test_user"
    )
    print(">>> Testing Shipping Query")
    async for event in runner.run_async(
        user_id="test_user",
        session_id=session1.id,
        new_message=types.Content(
            role="user",
            parts=[types.Part.from_text(text="Quanto tempo demora a entrega padrão?")],
        ),
    ):
        if event.output is not None:
            print(f"OUTPUT: {event.output}")
        if getattr(event, "content", None) is not None:
            print(f"CONTENT: {event.content}")

    session2 = await runner.session_service.create_session(
        app_name=app.name, user_id="test_user"
    )
    print("\n>>> Testing Unrelated Query")
    async for event in runner.run_async(
        user_id="test_user",
        session_id=session2.id,
        new_message=types.Content(
            role="user", parts=[types.Part.from_text(text="Qual a capital da França?")]
        ),
    ):
        if event.output is not None:
            print(f"OUTPUT: {event.output}")
        if getattr(event, "content", None) is not None:
            print(f"CONTENT: {event.content}")


if __name__ == "__main__":
    asyncio.run(run())
