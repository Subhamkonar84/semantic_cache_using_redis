from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Chat model (Azure AI Foundry endpoint)
    chat_endpoint: str
    chat_api_key: str
    chat_deployment: str

    # Embeddings model (Azure AI Foundry endpoint)
    embedding_endpoint: str
    embedding_api_key: str
    embedding_deployment: str

    # Redis
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0

    # Semantic Cache
    similarity_threshold: float = 0.92
    cache_dump_path: str = "cache_dump.json"


settings = Settings()
