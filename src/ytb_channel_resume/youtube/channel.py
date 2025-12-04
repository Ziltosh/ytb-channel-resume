"""Extraction des vidéos d'une chaîne YouTube via yt-dlp."""

from dataclasses import dataclass
from datetime import datetime
from typing import Callable
import yt_dlp


@dataclass
class VideoInfo:
    """Informations sur une vidéo YouTube."""
    video_id: str
    title: str
    url: str
    upload_date: datetime | None
    duration: int  # secondes
    description: str
    channel_name: str
    channel_id: str


class ChannelExtractor:
    """Extrait la liste des vidéos d'une chaîne YouTube."""

    # Durée minimum en secondes (60s = exclut les shorts)
    MIN_DURATION_SECONDS = 60

    def __init__(self, channel_url: str, language: str = "fr"):
        """
        Args:
            channel_url: URL de la chaîne YouTube
            language: Langue pour les métadonnées (titres, descriptions). Défaut: "fr"
        """
        self.channel_url = self._normalize_channel_url(channel_url)
        self.language = language
        self._channel_info: dict | None = None

    def _normalize_channel_url(self, url: str) -> str:
        """Normalise l'URL pour pointer vers les vidéos (pas les shorts)."""
        # Retirer /videos, /shorts, /streams etc. à la fin
        url = url.rstrip('/')
        for suffix in ['/videos', '/shorts', '/streams', '/playlists', '/community']:
            if url.endswith(suffix):
                url = url[:-len(suffix)]
        # Ajouter /videos pour cibler uniquement les vidéos longues
        return url + '/videos'

    def _get_ydl_opts(self, **extra_opts) -> dict:
        """Options de base pour yt-dlp avec langue configurée."""
        opts = {
            'quiet': True,
            'no_warnings': True,
            'extractor_args': {'youtube': {'lang': [self.language]}},
        }
        opts.update(extra_opts)
        return opts

    def get_channel_info(self) -> dict:
        """Retourne les infos de la chaîne."""
        if self._channel_info is None:
            ydl_opts = self._get_ydl_opts(
                extract_flat=True,
                playlist_items='1',
            )
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(self.channel_url, download=False)
                self._channel_info = {
                    'channel_name': info.get('channel') or info.get('uploader', 'Unknown'),
                    'channel_id': info.get('channel_id', ''),
                    'channel_url': info.get('channel_url') or self.channel_url,
                }
        return self._channel_info

    def get_all_videos(
        self,
        limit: int | None = None,
        min_duration: int | None = None,
        progress_callback: Callable[[int], None] | None = None
    ) -> list[VideoInfo]:
        """
        Extrait toutes les vidéos de la chaîne (exclut les shorts par défaut).

        Args:
            limit: Nombre maximum de vidéos à extraire (None = toutes)
            min_duration: Durée minimum en secondes (défaut: 60s pour exclure shorts)
            progress_callback: Fonction appelée avec le nombre de vidéos trouvées

        Returns:
            Liste des VideoInfo
        """
        min_dur = min_duration if min_duration is not None else self.MIN_DURATION_SECONDS

        ydl_opts = self._get_ydl_opts(
            extract_flat='in_playlist',
            ignoreerrors=True,
        )

        videos: list[VideoInfo] = []
        channel_info = self.get_channel_info()

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            playlist_info = ydl.extract_info(self.channel_url, download=False)

            if not playlist_info:
                return videos

            entries = playlist_info.get('entries', [])

            for entry in entries:
                if entry is None:
                    continue

                # Filtrer les shorts (durée < min_duration)
                duration = entry.get('duration') or 0
                if duration < min_dur:
                    continue

                # Parse upload date
                upload_date = None
                if entry.get('upload_date'):
                    try:
                        upload_date = datetime.strptime(entry['upload_date'], '%Y%m%d')
                    except ValueError:
                        pass

                video = VideoInfo(
                    video_id=entry.get('id', ''),
                    title=entry.get('title', 'Unknown'),
                    url=entry.get('url') or f"https://www.youtube.com/watch?v={entry.get('id', '')}",
                    upload_date=upload_date,
                    duration=duration,
                    description=entry.get('description') or '',
                    channel_name=channel_info['channel_name'],
                    channel_id=channel_info['channel_id'],
                )
                videos.append(video)

                if progress_callback:
                    progress_callback(len(videos))

                # Appliquer la limite après filtrage
                if limit and len(videos) >= limit:
                    break

        return videos
