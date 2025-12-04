"""Orchestration du pipeline RAG."""

from .base import AIProvider, AIResponse
from ..indexing.embedder import TranscriptEmbedder
from ..indexing.vectorstore import VectorStore


class RAGEngine:
    """Moteur RAG pour interroger les transcriptions."""

    def __init__(
        self,
        vectorstore: VectorStore,
        embedder: TranscriptEmbedder,
        ai_provider: AIProvider,
        n_results: int = 10
    ):
        self.vectorstore = vectorstore
        self.embedder = embedder
        self.ai_provider = ai_provider
        self.n_results = n_results

    def query(self, question: str, n_results: int | None = None) -> AIResponse:
        """
        Pipeline RAG complet.

        Args:
            question: Question de l'utilisateur
            n_results: Nombre de résultats de recherche (override)

        Returns:
            AIResponse avec réponse et citations
        """
        # 1. Embedding de la question
        query_embedding = self.embedder.embed_query(question)

        # 2. Recherche sémantique
        results = n_results or self.n_results
        relevant_chunks = self.vectorstore.search(
            query_embedding,
            n_results=results
        )

        if not relevant_chunks:
            return AIResponse(
                answer="Aucun contenu pertinent trouvé dans les transcriptions indexées.",
                citations=[],
                model=self.ai_provider.model if hasattr(self.ai_provider, 'model') else ""
            )

        # 3. Génération avec contexte
        return self.ai_provider.query(question, relevant_chunks)

    def stream_query(self, question: str, n_results: int | None = None):
        """
        Pipeline RAG avec streaming.

        Args:
            question: Question de l'utilisateur
            n_results: Nombre de résultats de recherche

        Yields:
            Tokens de la réponse
        """
        # 1. Embedding de la question
        query_embedding = self.embedder.embed_query(question)

        # 2. Recherche sémantique
        results = n_results or self.n_results
        relevant_chunks = self.vectorstore.search(
            query_embedding,
            n_results=results
        )

        if not relevant_chunks:
            yield "Aucun contenu pertinent trouvé dans les transcriptions indexées."
            return

        # 3. Streaming de la génération
        yield from self.ai_provider.stream_query(question, relevant_chunks)

    def search_only(self, question: str, n_results: int | None = None) -> list[dict]:
        """
        Recherche sémantique sans génération IA.

        Args:
            question: Texte de recherche
            n_results: Nombre de résultats

        Returns:
            Liste des chunks pertinents
        """
        query_embedding = self.embedder.embed_query(question)
        return self.vectorstore.search(
            query_embedding,
            n_results=n_results or self.n_results
        )
