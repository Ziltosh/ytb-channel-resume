"""Interface CLI pour ytb-channel-resume."""

from pathlib import Path
from typing import Annotated, Optional
import os
import unicodedata

# Désactiver le warning tokenizers avant l'import
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table
from rich.panel import Panel
from rich.markdown import Markdown
from dotenv import load_dotenv

from .core.groups import GroupManager

# Charger les variables d'environnement
load_dotenv()

app = typer.Typer(
    name="ytb-resume",
    help="YouTube Channel Transcript Indexer & AI Query System",
    no_args_is_help=True,
)
console = Console()

# Sous-app pour les commandes de groupe
group_app = typer.Typer(help="Gérer les groupes de chaînes")


def get_data_dir() -> Path:
    """Retourne le répertoire de données."""
    return Path(os.getenv("YTB_DATA_DIR", "./data"))


def get_channel_dir(channel_name: str) -> Path:
    """Retourne le répertoire d'une chaîne (crée si nécessaire)."""
    # Nettoyer le nom pour en faire un nom de dossier valide
    safe_name = "".join(c if c.isalnum() or c in " -_" else "_" for c in channel_name)
    safe_name = safe_name.strip().replace(" ", "_").lower()
    return get_data_dir() / "channels" / safe_name


def list_channels() -> list[tuple[str, Path]]:
    """Liste les chaînes disponibles."""
    channels_dir = get_data_dir() / "channels"
    if not channels_dir.exists():
        return []

    result = []
    for channel_path in sorted(channels_dir.iterdir()):
        if channel_path.is_dir() and (channel_path / "transcripts").exists():
            result.append((channel_path.name, channel_path))
    return result


@app.command()
def download(
    channel_url: Annotated[str, typer.Argument(help="URL de la chaîne YouTube")],
    languages: Annotated[str, typer.Option("--lang", "-l", help="Langues préférées (séparées par des virgules)")] = "fr,en",
    limit: Annotated[Optional[int], typer.Option("--limit", "-n", help="Nombre maximum de vidéos")] = None,
    skip_existing: Annotated[bool, typer.Option("--skip-existing/--force", help="Ignorer les vidéos déjà traitées")] = True,
    fallback: Annotated[bool, typer.Option("--fallback/--no-fallback", help="Transcrire localement si pas de sous-titres YouTube")] = False,
    whisper_model: Annotated[str, typer.Option("--whisper-model", help="Modèle Whisper: tiny, base, small, medium, large")] = "base",
    use_mlx: Annotated[bool, typer.Option("--mlx/--no-mlx", help="Utiliser MLX (GPU Metal) si disponible")] = True,
    engine: Annotated[str, typer.Option("--engine", "-e", help="Moteur ASR: auto, parakeet, whisper")] = "auto",
    cookies: Annotated[Optional[str], typer.Option("--cookies", "-k", help="Navigateur pour cookies: chrome, firefox, safari, edge")] = None,
    sleep: Annotated[float, typer.Option("--sleep", "-s", help="Délai entre requêtes en secondes (évite rate limiting)")] = 2.0,
):
    """
    Télécharge les transcriptions d'une chaîne YouTube.

    Les données sont stockées dans data/channels/<nom-chaine>/

    Pour éviter le rate limiting YouTube, utilisez --cookies pour vous authentifier
    via les cookies de votre navigateur (recommandé: --cookies chrome).

    Moteurs ASR (si --fallback activé):
      - auto: Parakeet si disponible, sinon Whisper (défaut)
      - parakeet: Ultra-rapide, 25 langues européennes (~1s/h audio)
      - whisper: Plus lent mais 99+ langues

    Exemples:
        ytb-resume download "https://www.youtube.com/@channelname"
        ytb-resume download "https://www.youtube.com/@channelname" --cookies chrome
        ytb-resume download "https://www.youtube.com/@channelname" --limit 10
        ytb-resume download "https://www.youtube.com/@channelname" --fallback
    """
    from .youtube.channel import ChannelExtractor
    from .youtube.transcript import TranscriptExtractor

    lang_list = [l.strip() for l in languages.split(",")]

    console.print(f"\n[bold blue]Extraction des vidéos de la chaîne...[/]")

    # Extraire la liste des vidéos (utiliser la première langue préférée pour les métadonnées)
    extractor = ChannelExtractor(channel_url, language=lang_list[0])

    # Récupérer le nom de la chaîne
    channel_info = extractor.get_channel_info()
    channel_name = channel_info["channel_name"]

    # Créer le répertoire de la chaîne
    channel_dir = get_channel_dir(channel_name)
    output = channel_dir / "transcripts"
    output.mkdir(parents=True, exist_ok=True)

    console.print(f"[dim]Chaîne: {channel_name}[/]")

    # Récupérer les vidéos existantes pour filtrage
    existing = {p.stem for p in output.glob("*.json")} if skip_existing else set()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Récupération de la liste des vidéos...", total=None)
        # Récupérer toutes les vidéos, le limit s'appliquera après filtrage
        videos = extractor.get_all_videos(limit=None)
        progress.update(task, completed=True)

    console.print(f"[green]✓[/] {len(videos)} vidéos trouvées")

    # Filtrer les vidéos déjà traitées
    if skip_existing:
        videos = [v for v in videos if v.video_id not in existing]
        console.print(f"[dim]{len(existing)} vidéos déjà traitées, {len(videos)} restantes[/]")

    # Appliquer la limite après filtrage des existantes
    if limit and len(videos) > limit:
        videos = videos[:limit]
        console.print(f"[dim]Limité à {limit} vidéos[/]")

    if not videos:
        console.print("[yellow]Aucune nouvelle vidéo à traiter.[/]")
        return

    # Extraire les transcriptions
    transcript_extractor = TranscriptExtractor(
        preferred_languages=lang_list,
        use_whisper_fallback=fallback,
        whisper_model=whisper_model,
        use_mlx=use_mlx,
        transcription_engine=engine,
        cookies_from_browser=cookies,
        sleep_interval=sleep,
    )

    if cookies:
        console.print(f"[dim]Cookies: {cookies} | Délai: {sleep}s entre requêtes[/]")
    else:
        console.print(f"[dim]Délai: {sleep}s entre requêtes (utilisez --cookies chrome pour éviter le rate limiting)[/]")

    if fallback:
        # Afficher le moteur ASR qui sera utilisé
        if engine == "parakeet" or (engine == "auto" and transcript_extractor._is_parakeet_available()):
            console.print("[dim]ASR fallback activé (moteur: [bold]Parakeet[/] - ultra-rapide)[/]")
        elif transcript_extractor._is_mlx_available() and use_mlx:
            console.print(f"[dim]ASR fallback activé (moteur: Whisper MLX GPU, modèle: {whisper_model})[/]")
        else:
            console.print(f"[dim]ASR fallback activé (moteur: Whisper CPU, modèle: {whisper_model})[/]")

    success = 0
    failed = 0
    asr_fallback_used = False

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Extraction des transcriptions...", total=len(videos))

        for video in videos:
            progress.update(task, description=f"[cyan]{video.title[:50]}...[/]")

            # Détecter si on passe en mode ASR fallback
            was_rate_limited = transcript_extractor._rate_limited

            try:
                transcript = transcript_extractor.extract(video)

                # Notifier si on vient de basculer en ASR
                if transcript_extractor._rate_limited and not was_rate_limited:
                    asr_fallback_used = True
                    progress.console.print("\n[yellow]⚠ YouTube rate limiting détecté - basculement vers ASR local[/]")
                    if transcript_extractor._is_parakeet_available():
                        progress.console.print("[dim]  Moteur: Parakeet (ultra-rapide)[/]")
                    elif transcript_extractor._is_mlx_available() and use_mlx:
                        progress.console.print(f"[dim]  Moteur: Whisper MLX GPU (modèle: {whisper_model})[/]")
                    else:
                        progress.console.print(f"[dim]  Moteur: Whisper CPU (modèle: {whisper_model})[/]")

                if transcript:
                    transcript.save(output)
                    success += 1
                else:
                    failed += 1
            except Exception as e:
                console.print(f"[red]Erreur pour {video.video_id}: {e}[/]")
                failed += 1

            progress.advance(task)

    console.print(f"\n[bold green]✓ Terminé![/]")
    console.print(f"  • {success} transcriptions extraites")
    console.print(f"  • {failed} échecs")
    if asr_fallback_used:
        console.print(f"  • [yellow]ASR local utilisé (rate limiting YouTube)[/]")
    console.print(f"  • Chaîne: {channel_dir}")

    return channel_dir, success  # Retourner pour réutilisation par sync


@app.command()
def sync(
    channel_url: Annotated[str, typer.Argument(help="URL de la chaîne YouTube")],
    languages: Annotated[str, typer.Option("--lang", "-l", help="Langues préférées (séparées par des virgules)")] = "fr,en",
    limit: Annotated[Optional[int], typer.Option("--limit", "-n", help="Nombre maximum de vidéos")] = None,
    skip_existing: Annotated[bool, typer.Option("--skip-existing/--force", help="Ignorer les vidéos déjà traitées")] = True,
    fallback: Annotated[bool, typer.Option("--fallback/--no-fallback", help="Transcrire localement si pas de sous-titres YouTube")] = False,
    whisper_model: Annotated[str, typer.Option("--whisper-model", help="Modèle Whisper: tiny, base, small, medium, large")] = "base",
    use_mlx: Annotated[bool, typer.Option("--mlx/--no-mlx", help="Utiliser MLX (GPU Metal) si disponible")] = True,
    engine: Annotated[str, typer.Option("--engine", "-e", help="Moteur ASR: auto, parakeet, whisper")] = "auto",
    cookies: Annotated[Optional[str], typer.Option("--cookies", "-k", help="Navigateur pour cookies: chrome, firefox, safari, edge")] = None,
    sleep: Annotated[float, typer.Option("--sleep", "-s", help="Délai entre requêtes en secondes (évite rate limiting)")] = 2.0,
    chunk_size: Annotated[int, typer.Option("--chunk-size", help="Taille des chunks en caractères")] = 1500,
    embedding_model: Annotated[str, typer.Option("--embedding-model", help="Modèle d'embedding")] = "all-MiniLM-L6-v2",
):
    """
    Télécharge et indexe les transcriptions d'une chaîne YouTube (download + index).

    C'est un raccourci pour exécuter download puis index en une seule commande.

    Exemples:
        ytb-resume sync "https://www.youtube.com/@channelname"
        ytb-resume sync "https://www.youtube.com/@channelname" --limit 10
        ytb-resume sync "https://www.youtube.com/@channelname" --fallback
    """
    from .youtube.channel import ChannelExtractor
    from .youtube.transcript import TranscriptExtractor, Transcript
    from .indexing.chunker import TranscriptChunker
    from .indexing.embedder import TranscriptEmbedder
    from .indexing.vectorstore import VectorStore

    lang_list = [l.strip() for l in languages.split(",")]

    # === PHASE 1: DOWNLOAD ===
    console.print(f"\n[bold blue]═══ PHASE 1: Téléchargement ═══[/]")

    extractor = ChannelExtractor(channel_url, language=lang_list[0])
    channel_info = extractor.get_channel_info()
    channel_name = channel_info["channel_name"]

    channel_dir = get_channel_dir(channel_name)
    output = channel_dir / "transcripts"
    output.mkdir(parents=True, exist_ok=True)

    console.print(f"[dim]Chaîne: {channel_name}[/]")

    existing = {p.stem for p in output.glob("*.json")} if skip_existing else set()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Récupération de la liste des vidéos...", total=None)
        videos = extractor.get_all_videos(limit=None)
        progress.update(task, completed=True)

    console.print(f"[green]✓[/] {len(videos)} vidéos trouvées")

    if skip_existing:
        videos = [v for v in videos if v.video_id not in existing]
        console.print(f"[dim]{len(existing)} vidéos déjà traitées, {len(videos)} restantes[/]")

    if limit and len(videos) > limit:
        videos = videos[:limit]
        console.print(f"[dim]Limité à {limit} vidéos[/]")

    download_success = 0

    if videos:
        transcript_extractor = TranscriptExtractor(
            preferred_languages=lang_list,
            use_whisper_fallback=fallback,
            whisper_model=whisper_model,
            use_mlx=use_mlx,
            transcription_engine=engine,
            cookies_from_browser=cookies,
            sleep_interval=sleep,
        )

        if cookies:
            console.print(f"[dim]Cookies: {cookies} | Délai: {sleep}s entre requêtes[/]")
        else:
            console.print(f"[dim]Délai: {sleep}s entre requêtes[/]")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Extraction des transcriptions...", total=len(videos))

            for video in videos:
                progress.update(task, description=f"[cyan]{video.title[:50]}...[/]")

                try:
                    transcript = transcript_extractor.extract(video)
                    if transcript:
                        transcript.save(output)
                        download_success += 1
                except Exception:
                    pass

                progress.advance(task)

        console.print(f"[green]✓[/] {download_success} transcriptions téléchargées")
    else:
        console.print("[yellow]Aucune nouvelle vidéo à télécharger.[/]")

    # === PHASE 2: INDEX ===
    console.print(f"\n[bold blue]═══ PHASE 2: Indexation ═══[/]")

    transcripts_path = channel_dir / "transcripts"
    db = channel_dir / "chromadb"

    transcript_files = list(transcripts_path.glob("*.json"))

    if not transcript_files:
        console.print("[yellow]Aucune transcription à indexer.[/]")
        return

    console.print(f"[dim]Indexation de {len(transcript_files)} transcriptions...[/]")

    chunker = TranscriptChunker(max_chars=chunk_size)
    embedder = TranscriptEmbedder(model_name=embedding_model)
    vectorstore = VectorStore(persist_directory=db)

    total_chunks = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Indexation...", total=len(transcript_files))

        for filepath in transcript_files:
            progress.update(task, description=f"[cyan]{filepath.stem}[/]")

            try:
                transcript = Transcript.load(filepath)
                chunks = chunker.chunk_transcript(transcript)

                if chunks:
                    embeddings = embedder.embed_chunks(chunks, show_progress=False)
                    vectorstore.add_chunks(chunks, embeddings)
                    total_chunks += len(chunks)
            except Exception:
                pass

            progress.advance(task)

    console.print(f"[green]✓[/] {total_chunks} chunks indexés")

    # === RÉSUMÉ ===
    console.print(f"\n[bold green]═══ Synchronisation terminée ═══[/]")
    console.print(f"  • Chaîne: {channel_name}")
    console.print(f"  • {download_success} nouvelles transcriptions")
    console.print(f"  • {total_chunks} chunks dans l'index")
    console.print(f"  • Prêt pour les requêtes: ytb-resume query \"...\" -c {channel_dir.name}")


@app.command(name="channels")
def list_channels_cmd():
    """
    Liste les chaînes téléchargées.
    """
    channels = list_channels()

    if not channels:
        console.print("[yellow]Aucune chaîne trouvée.[/]")
        console.print("[dim]Utilisez 'ytb-resume download <url>' pour commencer.[/]")
        return

    table = Table(title="Chaînes disponibles")
    table.add_column("Nom", style="cyan")
    table.add_column("Vidéos", justify="right")
    table.add_column("Indexée", justify="center")

    for name, path in channels:
        transcripts = list((path / "transcripts").glob("*.json"))
        indexed = "✓" if (path / "chromadb").exists() else "✗"
        table.add_row(name, str(len(transcripts)), indexed)

    console.print()
    console.print(table)


def _resolve_group(group_name: str) -> list[Path]:
    """Résout un groupe en liste de répertoires de chaînes."""
    data_dir = get_data_dir()
    manager = GroupManager(data_dir)

    group = manager.get_group(group_name)
    if not group:
        console.print(f"[red]Groupe '{group_name}' non trouvé.[/]")
        raise typer.Exit(1)

    if not group.channels:
        console.print(f"[red]Le groupe '{group_name}' est vide.[/]")
        raise typer.Exit(1)

    channel_dirs = manager.get_channels_dirs(group_name)
    if not channel_dirs:
        console.print(f"[red]Aucune chaîne valide dans le groupe '{group_name}'.[/]")
        raise typer.Exit(1)

    return channel_dirs


def _resolve_channel(channel: str | None) -> Path:
    """Résout le chemin d'une chaîne par son nom ou affiche la liste."""
    channels = list_channels()

    if not channels:
        console.print("[red]Aucune chaîne trouvée.[/]")
        console.print("[dim]Utilisez 'ytb-resume download <url>' pour télécharger une chaîne.[/]")
        raise typer.Exit(1)

    if channel is None:
        if len(channels) == 1:
            # Une seule chaîne, l'utiliser par défaut
            return channels[0][1]
        else:
            # Plusieurs chaînes, demander de préciser
            console.print("[yellow]Plusieurs chaînes disponibles, précisez avec --channel:[/]")
            for name, path in channels:
                console.print(f"  • {name}")
            raise typer.Exit(1)

    # Chercher la chaîne par nom (partiel ou complet)
    # Normaliser en NFC pour gérer les différences d'encodage Unicode (macOS utilise NFD)
    channel_normalized = unicodedata.normalize("NFC", channel.lower())
    for name, path in channels:
        name_normalized = unicodedata.normalize("NFC", name.lower())
        if channel_normalized in name_normalized:
            return path

    console.print(f"[red]Chaîne '{channel}' non trouvée.[/]")
    console.print("[dim]Chaînes disponibles:[/]")
    for name, _ in channels:
        console.print(f"  • {name}")
    raise typer.Exit(1)


@app.command()
def index(
    channel: Annotated[Optional[str], typer.Option("--channel", "-c", help="Nom de la chaîne")] = None,
    chunk_size: Annotated[int, typer.Option("--chunk-size", help="Taille des chunks en caractères")] = 1500,
    embedding_model: Annotated[str, typer.Option("--embedding-model", help="Modèle d'embedding")] = "all-MiniLM-L6-v2",
):
    """
    Indexe les transcriptions d'une chaîne dans ChromaDB.

    Exemples:
        ytb-resume index                           # Si une seule chaîne
        ytb-resume index --channel pinceaux       # Chaîne spécifique
    """
    from .youtube.transcript import Transcript
    from .indexing.chunker import TranscriptChunker
    from .indexing.embedder import TranscriptEmbedder
    from .indexing.vectorstore import VectorStore

    channel_dir = _resolve_channel(channel)
    transcripts_path = channel_dir / "transcripts"
    db = channel_dir / "chromadb"

    # Charger les transcriptions
    transcript_files = list(transcripts_path.glob("*.json"))

    if not transcript_files:
        console.print(f"[red]Aucune transcription trouvée dans {transcripts_path}[/]")
        raise typer.Exit(1)

    console.print(f"[dim]Chaîne: {channel_dir.name}[/]")
    console.print(f"\n[bold blue]Indexation de {len(transcript_files)} transcriptions...[/]")

    # Initialiser les composants
    chunker = TranscriptChunker(max_chars=chunk_size)
    embedder = TranscriptEmbedder(model_name=embedding_model)
    vectorstore = VectorStore(persist_directory=db)

    total_chunks = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Indexation...", total=len(transcript_files))

        for filepath in transcript_files:
            progress.update(task, description=f"[cyan]{filepath.stem}[/]")

            try:
                transcript = Transcript.load(filepath)
                chunks = chunker.chunk_transcript(transcript)

                if chunks:
                    embeddings = embedder.embed_chunks(chunks, show_progress=False)
                    vectorstore.add_chunks(chunks, embeddings)
                    total_chunks += len(chunks)
            except Exception as e:
                console.print(f"[red]Erreur pour {filepath.name}: {e}[/]")

            progress.advance(task)

    console.print(f"\n[bold green]✓ Indexation terminée![/]")
    console.print(f"  • {total_chunks} chunks indexés")
    console.print(f"  • Base de données: {db}")


# Modèles disponibles par provider (décembre 2025)
MODELS = {
    "claude": {
        # Claude 4.5 (dernière génération)
        "opus": "claude-opus-4-5-20251101",
        "sonnet": "claude-sonnet-4-5-20250929",
        "haiku": "claude-haiku-4-5-20251001",
    },
    "gemini": {
        # Gemini 3 (dernière génération)
        "pro": "gemini-3-pro-preview",
        # Gemini 2.5
        "flash": "gemini-2.5-flash",
        "flash-lite": "gemini-2.5-flash-lite",
        "pro-2.5": "gemini-2.5-pro",
    },
}


def _resolve_model(provider: str, model: str | None) -> str:
    """Résout le nom du modèle (alias ou nom complet)."""
    if model is None:
        # Défauts: sonnet pour Claude, flash pour Gemini
        return MODELS[provider]["sonnet" if provider == "claude" else "flash"]

    # Si c'est un alias, le résoudre
    if model in MODELS.get(provider, {}):
        return MODELS[provider][model]

    # Sinon, utiliser tel quel (nom complet)
    return model


@app.command()
def query(
    question: Annotated[str, typer.Argument(help="Question à poser")],
    channel: Annotated[Optional[str], typer.Option("--channel", "-c", help="Nom de la chaîne")] = None,
    group: Annotated[Optional[str], typer.Option("--group", "-g", help="Nom du groupe de chaînes")] = None,
    provider: Annotated[str, typer.Option("--provider", "-p", help="Provider AI (claude/gemini)")] = None,
    model: Annotated[str, typer.Option("--model", "-m", help="Modèle: sonnet, opus, haiku, flash, pro ou nom complet")] = None,
    n_results: Annotated[int, typer.Option("--results", "-n", help="Nombre de résultats de recherche")] = 10,
    stream: Annotated[bool, typer.Option("--stream/--no-stream", help="Streaming de la réponse")] = True,
):
    """
    Pose une question sur les transcriptions d'une chaîne ou d'un groupe.

    Modèles disponibles:
      Claude: sonnet (défaut), opus, haiku  [Claude 4.5]
      Gemini: flash (défaut), pro, flash-lite  [Gemini 3 Pro / 2.5 Flash]

    Exemples:
        ytb-resume query "Quels sont les thèmes principaux?"
        ytb-resume query "Résume les conseils" --model opus
        ytb-resume query "Analyse" -c pinceaux -p gemini -m pro
        ytb-resume query "Compare les avis sur les VE" --group vehicules-electriques
    """
    from .indexing.embedder import TranscriptEmbedder
    from .indexing.vectorstore import VectorStore, MultiVectorStore
    from .ai.rag import RAGEngine

    # Vérifier qu'on a soit --channel soit --group (ou aucun pour défaut)
    if channel and group:
        console.print("[red]Utilisez --channel OU --group, pas les deux.[/]")
        raise typer.Exit(1)

    # Résoudre le vectorstore
    if group:
        # Mode groupe : multi-vectorstore
        channel_dirs = _resolve_group(group)
        stores = []
        valid_channels = []
        for channel_dir in channel_dirs:
            db = channel_dir / "chromadb"
            if db.exists():
                stores.append(VectorStore(persist_directory=db))
                valid_channels.append(channel_dir.name)

        if not stores:
            console.print(f"[red]Aucune chaîne indexée dans le groupe '{group}'.[/]")
            console.print("[dim]Exécutez d'abord 'ytb-resume index' sur les chaînes du groupe.[/]")
            raise typer.Exit(1)

        vectorstore = MultiVectorStore(stores)
        source_info = f"Groupe: {group} ({len(stores)} chaînes: {', '.join(valid_channels)})"
    else:
        # Mode chaîne unique
        channel_dir = _resolve_channel(channel)
        db = channel_dir / "chromadb"

        if not db.exists():
            console.print(f"[red]Base de données non trouvée pour cette chaîne.[/]")
            console.print("[dim]Exécutez d'abord 'ytb-resume index'[/]")
            raise typer.Exit(1)

        vectorstore = VectorStore(persist_directory=db)
        source_info = f"Chaîne: {channel_dir.name}"

    # Déterminer le provider
    provider_name = provider or os.getenv("YTB_DEFAULT_PROVIDER", "claude")

    # Résoudre le modèle
    resolved_model = _resolve_model(provider_name, model)

    # Initialiser le provider AI
    if provider_name == "claude":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            console.print("[red]ANTHROPIC_API_KEY non définie[/]")
            raise typer.Exit(1)

        from .ai.claude import ClaudeProvider
        ai_provider = ClaudeProvider(api_key=api_key, model=resolved_model)

    elif provider_name == "gemini":
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            console.print("[red]GOOGLE_API_KEY non définie[/]")
            raise typer.Exit(1)

        from .ai.gemini import GeminiProvider
        ai_provider = GeminiProvider(api_key=api_key, model=resolved_model)

    else:
        console.print(f"[red]Provider inconnu: {provider_name}[/]")
        raise typer.Exit(1)

    console.print(f"[dim]{source_info} | Modèle: {resolved_model}[/]")

    # Initialiser le RAG
    embedder = TranscriptEmbedder()
    rag = RAGEngine(
        vectorstore=vectorstore,
        embedder=embedder,
        ai_provider=ai_provider,
        n_results=n_results
    )

    console.print(f"\n[bold blue]Question:[/] {question}\n")

    if stream:
        console.print("[bold green]Réponse:[/]")
        full_response = ""
        for token in rag.stream_query(question, n_results=n_results):
            console.print(token, end="")
            full_response += token
        console.print("\n")
    else:
        with console.status("[bold green]Génération de la réponse..."):
            response = rag.query(question, n_results=n_results)

        console.print(Panel(
            Markdown(response.answer),
            title="[bold green]Réponse[/]",
            border_style="green"
        ))

        if response.citations:
            console.print("\n[bold yellow]Sources:[/]")
            for i, citation in enumerate(response.citations, 1):
                console.print(f"  [{i}] \"{citation.video_title}\" à {citation.timestamp}")
                console.print(f"      [link={citation.timestamp_url}]{citation.timestamp_url}[/link]")


@app.command()
def search(
    query_text: Annotated[str, typer.Argument(help="Texte à rechercher")],
    channel: Annotated[Optional[str], typer.Option("--channel", "-c", help="Nom de la chaîne")] = None,
    group: Annotated[Optional[str], typer.Option("--group", "-g", help="Nom du groupe de chaînes")] = None,
    n_results: Annotated[int, typer.Option("--results", "-n", help="Nombre de résultats")] = 10,
):
    """
    Recherche sémantique sans génération AI.

    Exemples:
        ytb-resume search "python asyncio"
        ytb-resume search "machine learning" --results 20
        ytb-resume search "batterie VE" --group vehicules-electriques
    """
    from .indexing.embedder import TranscriptEmbedder
    from .indexing.vectorstore import VectorStore, MultiVectorStore
    from .ai.base import format_timestamp, format_timestamp_url

    # Vérifier qu'on a soit --channel soit --group (ou aucun pour défaut)
    if channel and group:
        console.print("[red]Utilisez --channel OU --group, pas les deux.[/]")
        raise typer.Exit(1)

    # Résoudre le vectorstore
    if group:
        # Mode groupe : multi-vectorstore
        channel_dirs = _resolve_group(group)
        stores = []
        valid_channels = []
        for channel_dir in channel_dirs:
            db = channel_dir / "chromadb"
            if db.exists():
                stores.append(VectorStore(persist_directory=db))
                valid_channels.append(channel_dir.name)

        if not stores:
            console.print(f"[red]Aucune chaîne indexée dans le groupe '{group}'.[/]")
            raise typer.Exit(1)

        vectorstore = MultiVectorStore(stores)
        console.print(f"[dim]Groupe: {group} ({len(stores)} chaînes: {', '.join(valid_channels)})[/]")
    else:
        # Mode chaîne unique
        channel_dir = _resolve_channel(channel)
        db = channel_dir / "chromadb"

        if not db.exists():
            console.print(f"[red]Base de données non trouvée: {db}[/]")
            raise typer.Exit(1)

        vectorstore = VectorStore(persist_directory=db)
        console.print(f"[dim]Chaîne: {channel_dir.name}[/]")

    embedder = TranscriptEmbedder()

    console.print(f"\n[bold blue]Recherche:[/] {query_text}\n")

    with console.status("[bold green]Recherche en cours..."):
        query_embedding = embedder.embed_query(query_text)
        results = vectorstore.search(query_embedding, n_results=n_results)

    if not results:
        console.print("[yellow]Aucun résultat trouvé.[/]")
        return

    console.print(f"[green]{len(results)} résultats trouvés:[/]\n")

    for i, result in enumerate(results, 1):
        meta = result.get("metadata", {})
        timestamp = format_timestamp(meta.get("start_time", 0))
        url = format_timestamp_url(meta.get("video_url", ""), meta.get("start_time", 0))
        channel_name = meta.get('channel_name', '')

        # Afficher le nom de la chaîne en mode groupe
        channel_suffix = f" [magenta]({channel_name})[/]" if group and channel_name else ""

        console.print(f"[bold cyan]{i}.[/] {meta.get('video_title', 'Inconnu')}{channel_suffix} [dim]@ {timestamp}[/]")
        console.print(f"   [link={url}]{url}[/link]")
        console.print(f"   [dim]{result.get('text', '')[:200]}...[/]")
        console.print()


@app.command()
def stats(
    channel: Annotated[Optional[str], typer.Option("--channel", "-c", help="Nom de la chaîne")] = None,
):
    """
    Affiche les statistiques de l'index.
    """
    from .indexing.vectorstore import VectorStore

    channel_dir = _resolve_channel(channel)
    db = channel_dir / "chromadb"

    if not db.exists():
        console.print(f"[red]Base de données non trouvée: {db}[/]")
        raise typer.Exit(1)

    vectorstore = VectorStore(persist_directory=db)
    stats_data = vectorstore.get_stats()

    table = Table(title="Statistiques de l'index")
    table.add_column("Métrique", style="cyan")
    table.add_column("Valeur", style="green")

    table.add_row("Chaîne", channel_dir.name)
    table.add_row("Chunks indexés", str(stats_data["total_chunks"]))
    table.add_row("Vidéos uniques", str(stats_data["unique_videos"]))
    table.add_row("Chaînes", ", ".join(stats_data["channels"]) or "N/A")
    table.add_row("Base de données", str(db))

    console.print()
    console.print(table)


# Commandes de gestion des groupes
@group_app.command(name="create")
def group_create(
    name: Annotated[str, typer.Argument(help="Nom du groupe")],
    description: Annotated[str, typer.Option("--description", "-d", help="Description du groupe")] = "",
):
    """
    Crée un nouveau groupe.

    Exemple:
        ytb-resume group create "Apprentissage" --description "Chaînes éducatives"
    """
    data_dir = get_data_dir()
    manager = GroupManager(data_dir)

    try:
        group = manager.create_group(name, description)
        console.print(f"[green]✓[/] Groupe '[bold]{group.name}[/]' créé avec succès")
        if description:
            console.print(f"[dim]Description: {description}[/]")
    except ValueError as e:
        console.print(f"[red]✗ {e}[/]")
        raise typer.Exit(1)


@group_app.command(name="delete")
def group_delete(
    name: Annotated[str, typer.Argument(help="Nom du groupe à supprimer")],
):
    """
    Supprime un groupe.

    Exemple:
        ytb-resume group delete "Apprentissage"
    """
    data_dir = get_data_dir()
    manager = GroupManager(data_dir)

    group = manager.get_group(name)
    if not group:
        console.print(f"[red]✗ Groupe '{name}' non trouvé[/]")
        raise typer.Exit(1)

    # Confirmer la suppression
    if manager.delete_group(name):
        console.print(f"[green]✓[/] Groupe '[bold]{name}[/]' supprimé")
    else:
        console.print(f"[red]✗ Erreur lors de la suppression du groupe[/]")
        raise typer.Exit(1)


@group_app.command(name="add")
def group_add(
    group_name: Annotated[str, typer.Argument(help="Nom du groupe")],
    channel_name: Annotated[str, typer.Argument(help="Nom de la chaîne à ajouter")],
):
    """
    Ajoute une chaîne à un groupe.

    Exemple:
        ytb-resume group add "Apprentissage" "python-basics"
    """
    data_dir = get_data_dir()
    manager = GroupManager(data_dir)

    group = manager.get_group(group_name)
    if not group:
        console.print(f"[red]✗ Groupe '{group_name}' non trouvé[/]")
        raise typer.Exit(1)

    # Vérifier que la chaîne existe
    available_channels = {name for name, _ in list_channels()}
    if channel_name not in available_channels:
        console.print(f"[red]✗ Chaîne '{channel_name}' non trouvée[/]")
        console.print("[dim]Chaînes disponibles:[/]")
        for name in sorted(available_channels):
            console.print(f"  • {name}")
        raise typer.Exit(1)

    if channel_name in group.channels:
        console.print(f"[yellow]⚠ La chaîne '{channel_name}' est déjà dans le groupe '{group_name}'[/]")
        return

    if manager.add_channel_to_group(group_name, channel_name):
        console.print(f"[green]✓[/] Chaîne '[bold]{channel_name}[/]' ajoutée au groupe '[bold]{group_name}[/]'")
    else:
        console.print(f"[red]✗ Erreur lors de l'ajout de la chaîne[/]")
        raise typer.Exit(1)


@group_app.command(name="remove")
def group_remove(
    group_name: Annotated[str, typer.Argument(help="Nom du groupe")],
    channel_name: Annotated[str, typer.Argument(help="Nom de la chaîne à retirer")],
):
    """
    Retire une chaîne d'un groupe.

    Exemple:
        ytb-resume group remove "Apprentissage" "python-basics"
    """
    data_dir = get_data_dir()
    manager = GroupManager(data_dir)

    group = manager.get_group(group_name)
    if not group:
        console.print(f"[red]✗ Groupe '{group_name}' non trouvé[/]")
        raise typer.Exit(1)

    if channel_name not in group.channels:
        console.print(f"[yellow]⚠ La chaîne '{channel_name}' n'est pas dans le groupe '{group_name}'[/]")
        return

    if manager.remove_channel_from_group(group_name, channel_name):
        console.print(f"[green]✓[/] Chaîne '[bold]{channel_name}[/]' retirée du groupe '[bold]{group_name}[/]'")
    else:
        console.print(f"[red]✗ Erreur lors de la suppression de la chaîne[/]")
        raise typer.Exit(1)


@group_app.command(name="list")
def group_list():
    """
    Liste tous les groupes avec leurs chaînes.

    Exemple:
        ytb-resume group list
    """
    data_dir = get_data_dir()
    manager = GroupManager(data_dir)

    groups = manager.list_groups()

    if not groups:
        console.print("[yellow]Aucun groupe trouvé.[/]")
        console.print("[dim]Utilisez 'ytb-resume group create <nom>' pour créer un groupe.[/]")
        return

    for group in groups:
        title = f"[bold cyan]{group.name}[/]"
        if group.description:
            title += f" - {group.description}"

        console.print(f"\n{title}")

        if group.channels:
            table = Table(show_header=False, padding=(0, 1))
            for channel in sorted(group.channels):
                table.add_row(f"  • {channel}")
            console.print(table)
        else:
            console.print("[dim]  (aucune chaîne)[/]")


@group_app.command(name="show")
def group_show(
    name: Annotated[str, typer.Argument(help="Nom du groupe")],
):
    """
    Affiche les détails d'un groupe.

    Exemple:
        ytb-resume group show "Apprentissage"
    """
    data_dir = get_data_dir()
    manager = GroupManager(data_dir)

    group = manager.get_group(name)
    if not group:
        console.print(f"[red]✗ Groupe '{name}' non trouvé[/]")
        raise typer.Exit(1)

    table = Table(title=f"Groupe: {group.name}")
    table.add_column("Propriété", style="cyan")
    table.add_column("Valeur", style="green")

    table.add_row("Nom", group.name)
    table.add_row("Description", group.description or "-")
    table.add_row("Nombre de chaînes", str(len(group.channels)))

    console.print()
    console.print(table)

    if group.channels:
        console.print("\n[bold]Chaînes:[/]")
        for channel in sorted(group.channels):
            console.print(f"  • {channel}")


# Enregistrer la sous-app pour les groupes
app.add_typer(group_app, name="group")


if __name__ == "__main__":
    app()
