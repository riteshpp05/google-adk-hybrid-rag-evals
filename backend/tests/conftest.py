import pytest

from app.adk.agents import _MODEL_COOLDOWN_UNTIL
from app.core.config import Settings


@pytest.fixture(autouse=True)
def _reset_model_cooldowns() -> None:
    _MODEL_COOLDOWN_UNTIL.clear()


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        app_env="test",
        groq_api_key="gsk_test_key_for_unit_tests",
        warmup_embeddings_on_startup=False,
        database_url="postgresql://rag_user:test@localhost:5432/multimodal_rag",
    )
