"""Interface abstraite pour les providers AI."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator


@dataclass
class Citation:
    """Une citation de source."""
    video_title: str
    video_url: str
    timestamp: str  # Format "MM:SS" ou "HH:MM:SS"
    timestamp_url: str  # URL avec paramètre t=
    excerpt: str


@dataclass
class AIResponse:
    """Réponse de l'IA avec citations."""
    answer: str
    citations: list[Citation] = field(default_factory=list)
    model: str = ""
    tokens_used: int = 0


def format_timestamp(seconds: float) -> str:
    """Convertit des secondes en format lisible."""
    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)

    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def format_timestamp_url(video_url: str, seconds: float) -> str:
    """Génère une URL YouTube avec timestamp."""
    base_url = video_url.split("&")[0]  # Enlever les params existants
    if "?" in base_url:
        return f"{base_url}&t={int(seconds)}"
    return f"{base_url}?t={int(seconds)}"


class AIProvider(ABC):
    """Interface abstraite pour les providers AI."""

    @abstractmethod
    def query(self, question: str, context: list[dict]) -> AIResponse:
        """
        Génère une réponse avec contexte RAG.

        Args:
            question: Question de l'utilisateur
            context: Liste des chunks pertinents avec métadonnées

        Returns:
            AIResponse avec réponse et citations
        """
        pass

    @abstractmethod
    def stream_query(self, question: str, context: list[dict]) -> Iterator[str]:
        """
        Streaming de la réponse.

        Args:
            question: Question de l'utilisateur
            context: Liste des chunks pertinents

        Yields:
            Tokens de la réponse
        """
        pass

    def _build_system_prompt(self) -> str:
        """Prompt système commun."""
        return """Tu es un assistant qui répond aux questions en te basant UNIQUEMENT sur les transcriptions de vidéos YouTube fournies.

INSTRUCTIONS CRITIQUES:
1. Base tes réponses UNIQUEMENT sur le contexte fourni - ne jamais inventer d'informations
2. Quand tu cites une source, utilise ce format: (📺 "Titre de la vidéo" à MM:SS)
3. Si l'information n'est pas dans le contexte, dis-le clairement
4. Synthétise les informations de plusieurs vidéos si pertinent
5. Sois précis et structuré dans tes réponses"""

    def _build_user_message(self, question: str, context: list[dict]) -> str:
        """Formate le message utilisateur avec contexte."""
        context_parts = []

        for i, chunk in enumerate(context, 1):
            meta = chunk.get("metadata", {})
            timestamp = format_timestamp(meta.get("start_time", 0))
            video_title = meta.get('video_title', 'Inconnu')
            context_parts.append(
                f"=== EXTRAIT {i} ===\n"
                f"Vidéo: \"{video_title}\"\n"
                f"Timestamp: {timestamp}\n"
                f"Contenu: {chunk.get('text', '')}"
            )

        context_text = "\n\n".join(context_parts)

        return f"""CONTEXTE (extraits de transcriptions YouTube):

{context_text}

===

QUESTION: {question}

Réponds en citant tes sources avec le format: (📺 "Titre de la vidéo" à MM:SS)"""
