import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel

from app.cache import SemanticCache
from app.embeddings import get_embedding
from app.llm import get_chat_response

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

# Module-level cache instance, populated inside lifespan.
_cache: SemanticCache | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _cache
    logger.info("Starting up — initialising semantic cache...")
    _cache = SemanticCache()
    _cache.load_from_disk()
    logger.info("Startup complete.")

    yield  # ← application runs here

    logger.info("Shutting down — persisting cache to disk...")
    _cache.save_to_disk()
    _cache.close()
    logger.info("Shutdown complete.")


app = FastAPI(
    title="Semantic Cache Chatbot",
    description="Azure OpenAI wrapper with Redis-backed semantic caching.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str
    cache_hit: bool


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", tags=["ops"])
async def health():
    """Liveness probe."""
    return {"status": "ok"}


@app.get("/cache/stats", tags=["ops"])
async def cache_stats():
    """Return current cache statistics."""
    if _cache is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Cache not initialised.")
    return _cache.stats()


@app.post("/chat", response_model=ChatResponse, tags=["chat"])
async def chat(request: ChatRequest):
    """
    Send a message and get a response.

    - Checks the semantic cache first (cosine similarity >= threshold).
    - On a miss, calls Azure OpenAI and stores the result in cache.
    """
    if _cache is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Cache not initialised.")

    query = request.message.strip()
    if not query:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Message must not be empty.")

    # 1. Embed the incoming query.
    try:
        embedding = await get_embedding(query)
    except Exception as exc:
        logger.error("Embedding request failed: %s", exc)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Failed to generate embedding.") from exc

    # 2. Semantic cache lookup.
    cached_response = _cache.get(embedding)
    if cached_response is not None:
        return ChatResponse(response=cached_response, cache_hit=True)

    # 3. Cache miss — call the LLM.
    try:
        llm_response = await get_chat_response(query)
    except Exception as exc:
        logger.error("LLM request failed: %s", exc)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Failed to get response from LLM.") from exc

    # 4. Store in cache.
    _cache.set(query, embedding, llm_response)

    return ChatResponse(response=llm_response, cache_hit=False)
