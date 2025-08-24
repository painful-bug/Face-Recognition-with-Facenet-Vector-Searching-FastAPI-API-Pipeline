from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    DATABASE_URL: str = "postgresql+psycopg2://postgres:postgres@localhost:5432/training_images_face_recognition"
    APP_NAME: str = "Face Recognition Training API"
    FACE_TEMP_DIR: str = "faces"  # directory to temporarily write training images
    LOG_LEVEL: str = "info"
    QDRANT_URL: str | None = None
    QDRANT_ACCESS_KEY: str | None = None

    model_config = {
        "env_file": ".env",
        "case_sensitive": False,
        "extra": "ignore",
    }


@lru_cache
def get_settings() -> Settings:
    return Settings()
