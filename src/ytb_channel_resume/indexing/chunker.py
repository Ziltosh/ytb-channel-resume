"""Découpage des transcriptions en chunks pour l'indexation."""

from dataclasses import dataclass
import re
import uuid

from ..youtube.transcript import Transcript


@dataclass
class TranscriptChunk:
    """Un chunk de transcription avec métadonnées."""
    chunk_id: str
    video_id: str
    video_title: str
    video_url: str
    channel_name: str
    text: str
    start_time: float
    end_time: float
    chunk_index: int
    total_chunks: int


class TranscriptChunker:
    """Découpe les transcriptions en chunks optimisés pour les embeddings."""

    def __init__(
        self,
        max_chars: int = 1500,  # ~400 tokens pour all-MiniLM-L6-v2
        overlap_chars: int = 200,
    ):
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def chunk_transcript(self, transcript: Transcript) -> list[TranscriptChunk]:
        """
        Découpe une transcription en chunks avec chevauchement.

        Args:
            transcript: Transcription à découper

        Returns:
            Liste de TranscriptChunk
        """
        if not transcript.segments:
            return []

        # Construire le texte avec les timestamps
        segments_with_time = [
            (seg.start, seg.start + seg.duration, seg.text)
            for seg in transcript.segments
        ]

        chunks: list[TranscriptChunk] = []
        current_text = ""
        current_start = segments_with_time[0][0] if segments_with_time else 0
        current_end = current_start

        for start, end, text in segments_with_time:
            # Nettoyer le texte
            text = self._clean_text(text)
            if not text:
                continue

            # Si ajouter ce segment dépasse la limite
            if len(current_text) + len(text) + 1 > self.max_chars and current_text:
                # Sauvegarder le chunk actuel
                chunks.append(self._create_chunk(
                    transcript, current_text.strip(),
                    current_start, current_end, len(chunks)
                ))

                # Commencer un nouveau chunk avec overlap
                overlap_text = self._get_overlap_text(current_text)
                current_text = overlap_text + " " + text if overlap_text else text
                current_start = start
            else:
                current_text += " " + text if current_text else text

            current_end = end

        # Dernier chunk
        if current_text.strip():
            chunks.append(self._create_chunk(
                transcript, current_text.strip(),
                current_start, current_end, len(chunks)
            ))

        # Mettre à jour total_chunks
        total = len(chunks)
        for chunk in chunks:
            chunk.total_chunks = total

        return chunks

    def _clean_text(self, text: str) -> str:
        """Nettoie le texte."""
        # Supprimer les annotations [Musique], [Applaudissements], etc.
        text = re.sub(r'\[.*?\]', '', text)
        # Normaliser les espaces
        text = ' '.join(text.split())
        return text.strip()

    def _get_overlap_text(self, text: str) -> str:
        """Retourne les derniers caractères pour l'overlap."""
        if len(text) <= self.overlap_chars:
            return text

        # Essayer de couper à une limite de phrase
        overlap = text[-self.overlap_chars:]

        # Chercher le début d'une phrase dans l'overlap
        for sep in ['. ', '! ', '? ', ', ']:
            idx = overlap.find(sep)
            if idx != -1:
                return overlap[idx + len(sep):]

        return overlap

    def _create_chunk(
        self,
        transcript: Transcript,
        text: str,
        start_time: float,
        end_time: float,
        index: int
    ) -> TranscriptChunk:
        """Crée un TranscriptChunk."""
        return TranscriptChunk(
            chunk_id=f"{transcript.video_id}_{index}_{uuid.uuid4().hex[:8]}",
            video_id=transcript.video_id,
            video_title=transcript.video_title,
            video_url=transcript.video_url,
            channel_name=transcript.channel_name,
            text=text,
            start_time=start_time,
            end_time=end_time,
            chunk_index=index,
            total_chunks=0,  # Sera mis à jour après
        )
