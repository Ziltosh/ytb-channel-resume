"""Extraction des transcriptions de vidéos YouTube."""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import json
import tempfile
import re

import yt_dlp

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
    source: str  # "youtube_manual", "youtube_auto", "parakeet_mlx", "whisper_mlx", "whisper_cpu"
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
    """Extrait les transcriptions de vidéos YouTube via yt-dlp."""

    def __init__(
        self,
        preferred_languages: list[str] | None = None,
        use_whisper_fallback: bool = False,
        whisper_model: str = "base",
        use_mlx: bool = True,
        transcription_engine: str = "auto",  # "auto", "parakeet", "whisper"
        cookies_from_browser: str | None = None,  # "chrome", "firefox", "safari", etc.
        sleep_interval: float = 1.0,  # Délai entre les requêtes pour éviter le rate limiting
        auto_fallback_on_rate_limit: bool = True,  # Fallback ASR auto sur erreur 429
    ):
        self.preferred_languages = preferred_languages or ["fr", "en"]
        self.use_whisper_fallback = use_whisper_fallback
        self.whisper_model_name = whisper_model
        self.use_mlx = use_mlx
        self.transcription_engine = transcription_engine
        self.cookies_from_browser = cookies_from_browser
        self.sleep_interval = sleep_interval
        self.auto_fallback_on_rate_limit = auto_fallback_on_rate_limit
        self._whisper_model = None
        self._mlx_available = None
        self._parakeet_available = None
        self._parakeet_model = None
        self._rate_limited = False  # Flag pour savoir si on est rate-limité

    def extract(self, video_info: VideoInfo) -> Transcript | None:
        """
        Extrait la transcription d'une vidéo.

        Args:
            video_info: Informations sur la vidéo

        Returns:
            Transcript ou None si échec
        """
        # Si on est déjà rate-limité et que le fallback auto est activé, aller directement en ASR local
        if self._rate_limited and self.auto_fallback_on_rate_limit:
            return self._extract_with_local_asr(video_info)

        # Essayer d'abord avec yt-dlp (sous-titres YouTube)
        transcript, rate_limited = self._extract_with_ytdlp(video_info)

        if transcript is not None:
            return transcript

        # Si rate-limité, activer le flag pour les prochaines vidéos
        if rate_limited:
            self._rate_limited = True
            if self.auto_fallback_on_rate_limit:
                return self._extract_with_local_asr(video_info)

        # Fallback vers ASR local si activé manuellement
        if self.use_whisper_fallback:
            return self._extract_with_local_asr(video_info)

        return None

    def _extract_with_ytdlp(self, video_info: VideoInfo) -> tuple[Transcript | None, bool]:
        """
        Extrait les sous-titres via yt-dlp.

        Returns:
            Tuple (transcript, rate_limited) où rate_limited indique si YouTube a refusé (429)
        """
        import time
        import io
        import sys

        video_url = f"https://www.youtube.com/watch?v={video_info.video_id}"

        # Délai pour éviter le rate limiting
        if self.sleep_interval > 0:
            time.sleep(self.sleep_interval)

        rate_limited = False

        with tempfile.TemporaryDirectory() as tmpdir:
            output_template = str(Path(tmpdir) / "%(id)s")

            # Construire la liste des langues pour yt-dlp
            sub_langs = ",".join(self.preferred_languages)

            # Capturer stderr pour détecter les erreurs 429
            stderr_capture = io.StringIO()

            ydl_opts = {
                'quiet': True,
                'no_warnings': False,  # On veut les warnings pour détecter 429
                'skip_download': True,
                'writesubtitles': True,
                'writeautomaticsub': True,
                'subtitleslangs': [sub_langs],
                'subtitlesformat': 'json3',  # Format JSON avec timestamps
                'outtmpl': output_template,
                'ignoreerrors': True,  # Ne pas planter sur les erreurs
                'sleep_interval_subtitles': self.sleep_interval,  # Délai entre sous-titres
                'logger': type('Logger', (), {
                    'debug': lambda self, msg: None,
                    'info': lambda self, msg: None,
                    'warning': lambda self, msg: stderr_capture.write(msg + '\n'),
                    'error': lambda self, msg: stderr_capture.write(msg + '\n'),
                })(),
            }

            # Ajouter les cookies du navigateur si configuré
            if self.cookies_from_browser:
                ydl_opts['cookiesfrombrowser'] = (self.cookies_from_browser,)

            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    ydl.download([video_url])

                # Vérifier si on a eu une erreur 429
                captured = stderr_capture.getvalue()
                if '429' in captured or 'Too Many Requests' in captured:
                    rate_limited = True

                # Chercher le fichier de sous-titres généré
                tmppath = Path(tmpdir)

                # Chercher d'abord les sous-titres manuels, puis auto-générés
                sub_file = None
                source = "youtube_auto"
                language = "unknown"

                for lang in self.preferred_languages:
                    # Sous-titres manuels
                    manual_file = tmppath / f"{video_info.video_id}.{lang}.json3"
                    if manual_file.exists():
                        sub_file = manual_file
                        source = "youtube_manual"
                        language = lang
                        break

                    # Sous-titres auto-générés
                    auto_file = tmppath / f"{video_info.video_id}.{lang}.json3"
                    if auto_file.exists():
                        sub_file = auto_file
                        source = "youtube_auto"
                        language = lang
                        break

                # Si pas trouvé dans les langues préférées, prendre n'importe lequel
                if sub_file is None:
                    for f in tmppath.glob(f"{video_info.video_id}.*.json3"):
                        sub_file = f
                        # Extraire la langue du nom de fichier
                        parts = f.stem.split(".")
                        if len(parts) >= 2:
                            language = parts[-1]
                        break

                if sub_file is None:
                    return None, rate_limited

                # Parser le fichier JSON3
                segments = self._parse_json3_subtitles(sub_file)

                if not segments:
                    return None, rate_limited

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
                ), False

            except Exception:
                return None, rate_limited

    def _parse_json3_subtitles(self, filepath: Path) -> list[TranscriptSegment]:
        """Parse un fichier de sous-titres JSON3 de YouTube."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        segments = []
        events = data.get("events", [])

        for event in events:
            # Ignorer les événements sans segments de texte
            if "segs" not in event:
                continue

            start_ms = event.get("tStartMs", 0)
            duration_ms = event.get("dDurationMs", 0)

            # Combiner tous les segments de texte de l'événement
            text_parts = []
            for seg in event.get("segs", []):
                text = seg.get("utf8", "")
                if text and text.strip():
                    text_parts.append(text)

            full_text = "".join(text_parts).strip()

            # Nettoyer le texte (enlever les \n multiples, etc.)
            full_text = re.sub(r'\n+', ' ', full_text)
            full_text = re.sub(r'\s+', ' ', full_text).strip()

            if full_text:
                segments.append(TranscriptSegment(
                    text=full_text,
                    start=start_ms / 1000.0,
                    duration=duration_ms / 1000.0 if duration_ms > 0 else 0.0,
                ))

        return segments

    def _is_parakeet_available(self) -> bool:
        """Vérifie si parakeet-mlx est disponible."""
        if self._parakeet_available is None:
            try:
                import parakeet_mlx  # noqa: F401
                self._parakeet_available = True
            except ImportError:
                self._parakeet_available = False
        return self._parakeet_available

    def _is_mlx_available(self) -> bool:
        """Vérifie si MLX-Whisper est disponible."""
        if self._mlx_available is None:
            try:
                import mlx_whisper  # noqa: F401
                self._mlx_available = True
            except ImportError:
                self._mlx_available = False
        return self._mlx_available

    def _get_mlx_model_path(self) -> str:
        """Retourne le chemin du modèle MLX sur HuggingFace."""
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

    def _extract_with_parakeet(self, video_info: VideoInfo, audio_path: Path) -> Transcript | None:
        """Transcription via Parakeet-MLX (ultra-rapide, 25 langues EU)."""
        from parakeet_mlx import from_pretrained

        if self._parakeet_model is None:
            self._parakeet_model = from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")

        result = self._parakeet_model.transcribe(
            str(audio_path),
            chunk_duration=300.0,
            overlap_duration=15.0,
        )

        segments = []
        for sentence in result.sentences:
            segments.append(
                TranscriptSegment(
                    text=sentence.text.strip(),
                    start=sentence.start,
                    duration=sentence.end - sentence.start
                )
            )

        return Transcript(
            video_id=video_info.video_id,
            video_title=video_info.title,
            video_url=video_info.url,
            channel_name=video_info.channel_name,
            channel_id=video_info.channel_id,
            upload_date=video_info.upload_date,
            duration=video_info.duration,
            language="auto",
            source="parakeet_mlx",
            segments=segments,
        )

    def _extract_with_mlx_whisper(self, video_info: VideoInfo, audio_path: Path) -> Transcript | None:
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

    def _extract_with_openai_whisper(self, video_info: VideoInfo, audio_path: Path) -> Transcript | None:
        """Transcription via OpenAI Whisper (CPU)."""
        import whisper

        if self._whisper_model is None:
            self._whisper_model = whisper.load_model(self.whisper_model_name)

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

    def _should_use_parakeet(self) -> bool:
        """Détermine si Parakeet doit être utilisé selon la config."""
        if self.transcription_engine == "parakeet":
            return self._is_parakeet_available()
        if self.transcription_engine == "whisper":
            return False
        # Mode auto: préférer Parakeet si disponible (plus rapide)
        return self._is_parakeet_available()

    def _extract_with_local_asr(self, video_info: VideoInfo) -> Transcript | None:
        """Transcription via ASR local (Parakeet > MLX-Whisper > OpenAI Whisper)."""
        try:
            from .downloader import AudioDownloader
        except ImportError:
            return None

        downloader = AudioDownloader()
        audio_path = downloader.download_audio(video_info.video_id)

        if audio_path is None:
            return None

        try:
            # 1. Essayer Parakeet d'abord (ultra-rapide)
            if self._should_use_parakeet():
                return self._extract_with_parakeet(video_info, audio_path)

            # 2. Fallback MLX-Whisper (GPU Metal)
            if self.use_mlx and self._is_mlx_available():
                return self._extract_with_mlx_whisper(video_info, audio_path)

            # 3. Fallback OpenAI Whisper (CPU)
            try:
                import whisper  # noqa: F401
                return self._extract_with_openai_whisper(video_info, audio_path)
            except ImportError:
                return None

        finally:
            if audio_path.exists():
                audio_path.unlink()

    # Alias pour compatibilité
    def _extract_with_whisper(self, video_info: VideoInfo) -> Transcript | None:
        """Alias pour _extract_with_local_asr (compatibilité)."""
        return self._extract_with_local_asr(video_info)
