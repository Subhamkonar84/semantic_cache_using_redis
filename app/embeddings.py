from openai import AsyncOpenAI
from app.config import settings

_client = AsyncOpenAI(
    base_url=settings.embedding_endpoint,
    api_key=settings.embedding_api_key,
)


async def get_embedding(text: str) -> list[float]:
    response = await _client.embeddings.create(
        input=text,
        model=settings.embedding_deployment,
    )
    return response.data[0].embedding
