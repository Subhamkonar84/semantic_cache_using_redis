from openai import AsyncOpenAI
from app.config import settings

_client = AsyncOpenAI(
    base_url=settings.chat_endpoint,
    api_key=settings.chat_api_key,
)


async def get_chat_response(message: str) -> str:
    response = await _client.chat.completions.create(
        model=settings.chat_deployment,
        messages=[{"role": "user", "content": message}],
    )
    return response.choices[0].message.content
