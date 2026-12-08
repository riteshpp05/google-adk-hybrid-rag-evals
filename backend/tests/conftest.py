import pytest

from app.core.config import Settings


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        app_env="test",
        groq_api_key="gsk_test_key_for_unit_tests",
        warmup_embeddings_on_startup=False,
        database_url="postgresql://rag_user:test@localhost:5432/multimodal_rag",
    )
