"""Téléchargement audio pour transcription Whisper."""

from pathlib import Path
import tempfile
import yt_dlp


class AudioDownloader:
    """Télécharge l'audio des vidéos YouTube pour Whisper."""

    def __init__(self, output_dir: Path | None = None):
        self.output_dir = output_dir or Path(tempfile.gettempdir()) / "ytb_audio"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def download_audio(self, video_id: str) -> Path | None:
        """
        Télécharge l'audio d'une vidéo YouTube (sans ffmpeg).

        Args:
            video_id: ID de la vidéo YouTube

        Returns:
            Path du fichier audio ou None si échec
        """
        url = f"https://www.youtube.com/watch?v={video_id}"
        output_template = str(self.output_dir / f"{video_id}.%(ext)s")

        # Télécharger directement l'audio sans conversion (pas besoin de ffmpeg)
        ydl_opts = {
            'format': 'bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio',
            'outtmpl': output_template,
            'quiet': True,
            'no_warnings': True,
            # Pas de postprocessor = pas besoin de ffmpeg
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)

                # Récupérer le chemin du fichier téléchargé
                if info:
                    ext = info.get('ext', 'm4a')
                    audio_path = self.output_dir / f"{video_id}.{ext}"
                    if audio_path.exists():
                        return audio_path

            # Fallback: chercher le fichier
            for ext in ['m4a', 'webm', 'opus', 'mp3', 'wav']:
                path = self.output_dir / f"{video_id}.{ext}"
                if path.exists():
                    return path

            return None

        except Exception as e:
            print(f"Erreur téléchargement audio: {e}")
            return None

    def cleanup(self, video_id: str) -> None:
        """Supprime les fichiers audio temporaires."""
        for ext in ['m4a', 'webm', 'opus', 'mp3', 'wav']:
            path = self.output_dir / f"{video_id}.{ext}"
            if path.exists():
                path.unlink()
