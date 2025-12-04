"""Interface ChromaDB pour le stockage et la recherche vectorielle."""

from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

from .chunker import TranscriptChunk


class VectorStore:
    """Gère le stockage et la recherche vectorielle via ChromaDB."""

    def __init__(
        self,
        persist_directory: Path,
        collection_name: str = "transcripts"
    ):
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(anonymized_telemetry=False)
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(
        self,
        chunks: list[TranscriptChunk],
        embeddings: list[list[float]]
    ) -> None:
        """
        Ajoute des chunks avec leurs embeddings.

        Args:
            chunks: Liste de TranscriptChunk
            embeddings: Liste des embeddings correspondants
        """
        if not chunks:
            return

        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "video_id": c.video_id,
                    "video_title": c.video_title,
                    "video_url": c.video_url,
                    "channel_name": c.channel_name,
                    "start_time": c.start_time,
                    "end_time": c.end_time,
                    "chunk_index": c.chunk_index,
                    "total_chunks": c.total_chunks,
                }
                for c in chunks
            ]
        )

    def search(
        self,
        query_embedding: list[float],
        n_results: int = 10,
        where: dict[str, Any] | None = None
    ) -> list[dict]:
        """
        Recherche sémantique.

        Args:
            query_embedding: Vecteur de la requête
            n_results: Nombre de résultats
            where: Filtres optionnels

        Returns:
            Liste de résultats avec métadonnées
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"]
        )

        formatted = []
        if results and results["ids"]:
            for i, chunk_id in enumerate(results["ids"][0]):
                formatted.append({
                    "chunk_id": chunk_id,
                    "text": results["documents"][0][i] if results["documents"] else "",
                    "distance": results["distances"][0][i] if results["distances"] else 0,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                })

        return formatted

    def get_stats(self) -> dict:
        """Retourne les statistiques de la collection."""
        count = self.collection.count()

        # Récupérer les vidéos uniques
        all_data = self.collection.get(include=["metadatas"])
        video_ids = set()
        channels = set()

        if all_data and all_data["metadatas"]:
            for meta in all_data["metadatas"]:
                if meta:
                    video_ids.add(meta.get("video_id", ""))
                    channels.add(meta.get("channel_name", ""))

        return {
            "total_chunks": count,
            "unique_videos": len(video_ids),
            "channels": list(channels),
        }

    def delete_video(self, video_id: str) -> int:
        """
        Supprime tous les chunks d'une vidéo.

        Returns:
            Nombre de chunks supprimés
        """
        # Trouver les IDs à supprimer
        results = self.collection.get(
            where={"video_id": video_id},
            include=[]
        )

        if results and results["ids"]:
            self.collection.delete(ids=results["ids"])
            return len(results["ids"])
        return 0

    def clear(self) -> None:
        """Vide la collection."""
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": "cosine"}
        )


class MultiVectorStore:
    """Agrège plusieurs VectorStores pour recherche multi-chaînes."""

    def __init__(self, stores: list[VectorStore]):
        """
        Args:
            stores: Liste de VectorStore à agréger
        """
        self.stores = stores

    def search(
        self,
        query_embedding: list[float],
        n_results: int = 10,
        where: dict[str, Any] | None = None
    ) -> list[dict]:
        """
        Recherche dans toutes les bases et fusionne les résultats.

        Args:
            query_embedding: Vecteur de la requête
            n_results: Nombre total de résultats souhaités
            where: Filtres optionnels

        Returns:
            Liste des meilleurs résultats fusionnés, triés par distance
        """
        all_results = []

        # Récupérer plus de résultats par store pour avoir assez de choix
        results_per_store = max(n_results, 5)

        for store in self.stores:
            try:
                results = store.search(
                    query_embedding=query_embedding,
                    n_results=results_per_store,
                    where=where
                )
                all_results.extend(results)
            except Exception:
                # Ignorer les stores en erreur
                continue

        # Trier par distance (plus petit = meilleur) et prendre les top N
        all_results.sort(key=lambda x: x.get("distance", float("inf")))
        return all_results[:n_results]

    def get_stats(self) -> dict:
        """Retourne les statistiques agrégées."""
        total_chunks = 0
        all_video_ids = set()
        all_channels = set()

        for store in self.stores:
            try:
                stats = store.get_stats()
                total_chunks += stats["total_chunks"]
                all_channels.update(stats["channels"])
                # Note: on ne peut pas compter les vidéos uniques exactement sans accès aux données
            except Exception:
                continue

        return {
            "total_chunks": total_chunks,
            "unique_videos": "~",  # Approximatif car cross-store
            "channels": list(all_channels),
            "stores_count": len(self.stores),
        }
