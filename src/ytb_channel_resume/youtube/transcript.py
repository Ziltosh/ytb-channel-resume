"""Extraction des transcriptions de vidéos YouTube."""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import json

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
    IpBlocked,
    RequestBlocked,
)

from .channel import VideoInfo


@dataclass
class TranscriptSegment:
    """Un segment de transcription avec timestamp."""
    text: str
    start: float  # timestamp début en secondes
    duration: float


@dataclass
class Transcript:
    """Transcription complète d'une vidéo."""
    video_id: str
    video_title: str
    video_url: str
    channel_name: str
    channel_id: str
    upload_date: datetime | None
    duration: int
    language: str
    source: str  # "youtube_manual", "youtube_auto", "whisper"
    segments: list[TranscriptSegment] = field(default_factory=list)
    extracted_at: datetime = field(default_factory=datetime.now)

    @property
    def full_text(self) -> str:
        """Texte complet concaténé."""
        return " ".join(seg.text for seg in self.segments)

    def to_dict(self) -> dict:
        """Convertit en dictionnaire pour JSON."""
        return {
            "video_id": self.video_id,
            "video_title": self.video_title,
            "video_url": self.video_url,
            "channel_name": self.channel_name,
            "channel_id": self.channel_id,
            "upload_date": self.upload_date.isoformat() if self.upload_date else None,
            "duration": self.duration,
            "language": self.language,
            "source": self.source,
            "extracted_at": self.extracted_at.isoformat(),
            "segments": [
                {"text": s.text, "start": s.start, "duration": s.duration}
                for s in self.segments
            ],
            "full_text": self.full_text,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Transcript":
        """Crée depuis un dictionnaire JSON."""
        segments = [
            TranscriptSegment(
                text=s["text"],
                start=s["start"],
                duration=s["duration"]
            )
            for s in data.get("segments", [])
        ]
        return cls(
            video_id=data["video_id"],
            video_title=data["video_title"],
            video_url=data["video_url"],
            channel_name=data["channel_name"],
            channel_id=data.get("channel_id", ""),
            upload_date=datetime.fromisoformat(data["upload_date"]) if data.get("upload_date") else None,
            duration=data.get("duration", 0),
            language=data.get("language", "unknown"),
            source=data.get("source", "unknown"),
            segments=segments,
            extracted_at=datetime.fromisoformat(data["extracted_at"]) if data.get("extracted_at") else datetime.now(),
        )

    def save(self, output_dir: Path) -> Path:
        """Sauvegarde en JSON."""
        output_dir.mkdir(parents=True, exist_ok=True)
        filepath = output_dir / f"{self.video_id}.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return filepath

    @classmethod
    def load(cls, filepath: Path) -> "Transcript":
        """Charge depuis un fichier JSON."""
        with open(filepath, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


class TranscriptExtractor:
    """Extrait les transcriptions de vidéos YouTube."""

    def __init__(
        self,
        preferred_languages: list[str] | None = None,
        use_whisper_fallback: bool = False,  # Désactivé par défaut car lent
        whisper_model: str = "base",  # base pour qualité, tiny pour vitesse
        use_mlx: bool = True,  # Utiliser MLX-Whisper (GPU Metal) si disponible
    ):
        self.preferred_languages = preferred_languages or ["fr", "en"]
        self.use_whisper_fallback = use_whisper_fallback
        self.whisper_model_name = whisper_model
        self.use_mlx = use_mlx
        self._whisper_model = None
        self._mlx_available = None
        self._ytt_api = YouTubeTranscriptApi()

    def extract(self, video_info: VideoInfo) -> Transcript | None:
        """
        Extrait la transcription d'une vidéo.

        Args:
            video_info: Informations sur la vidéo

        Returns:
            Transcript ou None si échec
        """
        try:
            return self._extract_youtube_transcript(video_info)
        except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable, IpBlocked, RequestBlocked):
            # YouTube transcript non disponible ou IP bloquée -> fallback Whisper
            if self.use_whisper_fallback:
                return self._extract_with_whisper(video_info)
            return None
        except Exception:
            # Autre erreur inattendue -> essayer Whisper si activé
            if self.use_whisper_fallback:
                return self._extract_with_whisper(video_info)
            return None

    def _extract_youtube_transcript(self, video_info: VideoInfo) -> Transcript:
        """Extrait via youtube-transcript-api (nouvelle API v1.x)."""
        # Lister les transcripts disponibles
        transcript_list = self._ytt_api.list(video_info.video_id)

        # Chercher le meilleur transcript
        selected_transcript = None
        source = "youtube_auto"
        language = "unknown"

        # 1. Chercher une transcription manuelle dans les langues préférées
        for t in transcript_list:
            if not t.is_generated and t.language_code in self.preferred_languages:
                selected_transcript = t
                source = "youtube_manual"
                language = t.language_code
                break

        # 2. Chercher une transcription auto-générée dans les langues préférées
        if selected_transcript is None:
            for t in transcript_list:
                if t.is_generated and t.language_code in self.preferred_languages:
                    selected_transcript = t
                    source = "youtube_auto"
                    language = t.language_code
                    break

        # 3. Prendre n'importe quelle transcription disponible
        if selected_transcript is None:
            for t in transcript_list:
                selected_transcript = t
                source = "youtube_manual" if not t.is_generated else "youtube_auto"
                language = t.language_code
                break

        if selected_transcript is None:
            raise NoTranscriptFound(video_info.video_id, self.preferred_languages, transcript_list)

        # Récupérer le contenu via fetch avec la langue
        transcript_data = self._ytt_api.fetch(video_info.video_id, languages=[language])

        segments = [
            TranscriptSegment(
                text=entry.text,
                start=entry.start,
                duration=entry.duration
            )
            for entry in transcript_data
        ]

        return Transcript(
            video_id=video_info.video_id,
            video_title=video_info.title,
            video_url=video_info.url,
            channel_name=video_info.channel_name,
            channel_id=video_info.channel_id,
            upload_date=video_info.upload_date,
            duration=video_info.duration,
            language=language,
            source=source,
            segments=segments,
        )

    def _is_mlx_available(self) -> bool:
        """Vérifie si MLX-Whisper est disponible."""
        if self._mlx_available is None:
            try:
                import mlx_whisper
                self._mlx_available = True
            except ImportError:
                self._mlx_available = False
        return self._mlx_available

    def _get_mlx_model_path(self) -> str:
        """Retourne le chemin du modèle MLX sur HuggingFace."""
        # Mapping des noms de modèles vers les repos HuggingFace (suffixe -mlx)
        model_mapping = {
            "tiny": "mlx-community/whisper-tiny-mlx",
            "base": "mlx-community/whisper-base-mlx",
            "small": "mlx-community/whisper-small-mlx",
            "medium": "mlx-community/whisper-medium-mlx",
            "large": "mlx-community/whisper-large-v3-mlx",
            "large-v3": "mlx-community/whisper-large-v3-mlx",
            "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
            "distil-large-v3": "mlx-community/distil-whisper-large-v3",
        }
        return model_mapping.get(self.whisper_model_name, f"mlx-community/whisper-{self.whisper_model_name}-mlx")

    def _extract_with_mlx_whisper(self, video_info: VideoInfo, audio_path) -> Transcript | None:
        """Transcription via MLX-Whisper (GPU Metal acceleration)."""
        import mlx_whisper

        model_path = self._get_mlx_model_path()
        result = mlx_whisper.transcribe(
            str(audio_path),
            path_or_hf_repo=model_path,
            word_timestamps=False,
        )

        segments = [
            TranscriptSegment(
                text=seg["text"].strip(),
                start=seg["start"],
                duration=seg["end"] - seg["start"]
            )
            for seg in result.get("segments", [])
        ]

        return Transcript(
            video_id=video_info.video_id,
            video_title=video_info.title,
            video_url=video_info.url,
            channel_name=video_info.channel_name,
            channel_id=video_info.channel_id,
            upload_date=video_info.upload_date,
            duration=video_info.duration,
            language=result.get("language", "unknown"),
            source="whisper_mlx",
            segments=segments,
        )

    def _extract_with_openai_whisper(self, video_info: VideoInfo, audio_path) -> Transcript | None:
        """Transcription via OpenAI Whisper (CPU)."""
        import whisper

        # Charger le modèle Whisper (lazy)
        if self._whisper_model is None:
            self._whisper_model = whisper.load_model(self.whisper_model_name)

        # Transcrire
        result = self._whisper_model.transcribe(str(audio_path))

        segments = [
            TranscriptSegment(
                text=seg["text"].strip(),
                start=seg["start"],
                duration=seg["end"] - seg["start"]
            )
            for seg in result.get("segments", [])
        ]

        return Transcript(
            video_id=video_info.video_id,
            video_title=video_info.title,
            video_url=video_info.url,
            channel_name=video_info.channel_name,
            channel_id=video_info.channel_id,
            upload_date=video_info.upload_date,
            duration=video_info.duration,
            language=result.get("language", "unknown"),
            source="whisper_cpu",
            segments=segments,
        )

    def _extract_with_whisper(self, video_info: VideoInfo) -> Transcript | None:
        """Transcription via Whisper (MLX GPU ou CPU fallback)."""
        # Import lazy pour éviter de charger whisper si non nécessaire
        try:
            from .downloader import AudioDownloader
        except ImportError:
            return None

        # Télécharger l'audio
        downloader = AudioDownloader()
        audio_path = downloader.download_audio(video_info.video_id)

        if audio_path is None:
            return None

        try:
            # Essayer MLX-Whisper d'abord (GPU Metal)
            if self.use_mlx and self._is_mlx_available():
                return self._extract_with_mlx_whisper(video_info, audio_path)

            # Fallback vers OpenAI Whisper (CPU)
            try:
                import whisper
                return self._extract_with_openai_whisper(video_info, audio_path)
            except ImportError:
                return None

        finally:
            # Nettoyer le fichier audio
            if audio_path.exists():
                audio_path.unlink()
