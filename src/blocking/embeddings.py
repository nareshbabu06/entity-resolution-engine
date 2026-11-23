"""Dense vector embedding service using sentence-transformers.

Encodes entity attributes into L2-normalized dense embeddings for semantic blocking.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.config import get_settings


class EmbeddingService:
    """Service for encoding entity records into dense L2-normalized embedding vectors."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        batch_size: int = 256,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name or get_settings().embedding_model_name
        self.batch_size = batch_size
        self.device = device
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazily load the SentenceTransformer model on demand."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @staticmethod
    def clean_text(val: Optional[Union[str, float]]) -> str:
        """Normalize string: handle nulls/floats, strip leading/trailing whitespace."""
        if val is None or pd.isna(val):
            return ""
        s = str(val).strip()
        # Collapse multiple spaces
        return re.sub(r"\s+", " ", s)

    @staticmethod
    def clean_domain(domain: Optional[Union[str, float]]) -> str:
        """Normalize web domain by stripping protocol, www, paths, and lowercasing."""
        if domain is None or pd.isna(domain):
            return ""
        d = str(domain).strip().lower()
        d = re.sub(r"^https?://", "", d)
        d = re.sub(r"^www\.", "", d)
        # Remove query params or URL paths
        d = d.split("/")[0].split("?")[0].strip()
        return d

    @classmethod
    def format_entity_text(
        cls,
        name: Optional[Union[str, float]],
        city: Optional[Union[str, float]] = None,
        domain: Optional[Union[str, float]] = None,
    ) -> str:
        """Format and normalize entity attributes into an informative representation string."""
        c_name = cls.clean_text(name)
        c_city = cls.clean_text(city)
        c_domain = cls.clean_domain(domain)

        parts = [c_name]
        if c_city:
            parts.append(c_city)
        if c_domain:
            parts.append(c_domain)

        return " | ".join(parts) if parts else ""

    def prepare_texts(self, df: pd.DataFrame) -> List[str]:
        """Extract and format textual representations for each record in DataFrame."""
        names = df["name"] if "name" in df.columns else [None] * len(df)
        cities = df["city"] if "city" in df.columns else [None] * len(df)
        domains = df["domain"] if "domain" in df.columns else [None] * len(df)

        texts: List[str] = []
        for n, c, d in zip(names, cities, domains):
            texts.append(self.format_entity_text(n, c, d))
        return texts

    def encode_texts(
        self,
        texts: Sequence[str],
        batch_size: Optional[int] = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode a sequence of text strings into L2-normalized float32 vectors."""
        b_size = batch_size or self.batch_size
        # SentenceTransformers encode with normalize_embeddings=True provides unit L2 norm
        embeddings = self.model.encode(
            list(texts),
            batch_size=b_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embeddings.astype(np.float32)

    def encode_records(
        self,
        df: pd.DataFrame,
        batch_size: Optional[int] = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode DataFrame records (name + city + domain) into normalized embeddings."""
        texts = self.prepare_texts(df)
        return self.encode_texts(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )
