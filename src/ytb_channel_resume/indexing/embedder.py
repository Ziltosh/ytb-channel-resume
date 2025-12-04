"""Génération des embeddings pour les chunks de transcription."""

from sentence_transformers import SentenceTransformer

from .chunker import TranscriptChunk


class TranscriptEmbedder:
    """Génère les embeddings via sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Charge le modèle de façon lazy."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def embedding_dim(self) -> int:
        """Dimension des embeddings."""
        return self.model.get_sentence_embedding_dimension()

    def embed_chunks(
        self,
        chunks: list[TranscriptChunk],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> list[list[float]]:
        """
        Génère les embeddings pour une liste de chunks.

        Args:
            chunks: Liste de TranscriptChunk
            batch_size: Taille des batchs
            show_progress: Afficher la progression

        Returns:
            Liste des embeddings (vecteurs float)
        """
        texts = [chunk.text for chunk in chunks]
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """
        Génère l'embedding pour une requête.

        Args:
            query: Texte de la requête

        Returns:
            Vecteur embedding
        """
        embedding = self.model.encode(query, convert_to_numpy=True)
        return embedding.tolist()
