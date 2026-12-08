import asyncio
import logging
import math
import threading

from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType

from app.core.config import Settings
from app.core.exceptions import ConfigurationError

logger = logging.getLogger(__name__)

_BGE_M3_HF_ONNX_REPO = "onnx-community/bge-m3-ONNX"
_BGE_M3_ONNX_FILE = "onnx/model_quantized.onnx"


def _ensure_model_registered(model_name: str, expected_dim: int) -> None:
    """Register BAAI/bge-m3 via FastEmbed custom ONNX registry when not built in."""
    supported = {m["model"].lower() for m in TextEmbedding.list_supported_models()}
    if model_name.lower() in supported:
        return
    if model_name.lower() == "baai/bge-m3":
        TextEmbedding.add_custom_model(
            model=model_name,
            pooling=PoolingType.CLS,
            normalization=True,
            sources=ModelSource(hf=_BGE_M3_HF_ONNX_REPO),
            dim=expected_dim,
            model_file=_BGE_M3_ONNX_FILE,
            description="BAAI BGE-M3 multilingual dense embedding model (1024-d, quantized ONNX).",
            license="mit",
        )


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


class EmbeddingService:
    """Local BAAI/bge-m3 embedding generator backed by FastEmbed (zero API cost)."""

    def __init__(self, settings: Settings) -> None:
        self._model_name = settings.embedding_model
        self._expected_dim = settings.embedding_dim
        self._cache_dir = settings.fastembed_cache_path
        self._model: TextEmbedding | None = None
        self._init_lock = threading.Lock()

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def _get_or_load_model(self) -> TextEmbedding:
        if self._model is not None:
            return self._model
        with self._init_lock:
            if self._model is None:
                logger.info(
                    "Loading local FastEmbed model",
                    extra={"extra_data": {"model": self._model_name, "cache_dir": self._cache_dir}},
                )
                _ensure_model_registered(self._model_name, self._expected_dim)
                self._model = TextEmbedding(
                    model_name=self._model_name,
                    cache_dir=self._cache_dir,
                )
                logger.info("Local FastEmbed model loaded successfully")
        return self._model

    async def warmup(self) -> None:
        """Load the embedding model on a worker thread during startup."""
        await asyncio.to_thread(self._get_or_load_model)

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_or_load_model()
        normalized: list[list[float]] = []
        # Process in small slices with bounded ONNX batch_size to avoid RAM spikes on large PDFs
        chunk_step = 16
        for i in range(0, len(texts), chunk_step):
            batch = texts[i : i + chunk_step]
            raw_vectors = list(model.embed(batch, batch_size=8))
            for vec in raw_vectors:
                as_list = [float(x) for x in vec.tolist()]
                if len(as_list) != self._expected_dim:
                    raise ConfigurationError(
                        f"Embedding dimension mismatch: expected {self._expected_dim}, got {len(as_list)}"
                    )
                normalized.append(_l2_normalize(as_list))
        return normalized

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document chunks off the asyncio event loop."""
        return await asyncio.to_thread(self._embed_sync, texts)

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single query string off the asyncio event loop."""
        vectors = await self.embed_documents([text])
        return vectors[0]
