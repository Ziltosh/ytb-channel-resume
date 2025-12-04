# CLAUDE.md

Ce fichier guide Claude Code pour travailler avec ce projet.

## Description du projet

YouTube Channel Transcript Indexer - Outil CLI pour télécharger les transcriptions de chaînes YouTube, les indexer dans ChromaDB, et interroger le contenu via RAG avec Claude ou Gemini.

## Commandes de développement

### Commandes principales
- `uv run ytb-resume <command>` - Exécuter les commandes CLI
- `uv sync` - Installer/synchroniser les dépendances
- `uv run pytest` - Lancer les tests
- `uv run ruff check .` - Linter le code
- `uv run ruff format .` - Formater le code

### Commandes CLI disponibles
- `ytb-resume download <url>` - Télécharger les transcriptions d'une chaîne
- `ytb-resume channels` - Lister les chaînes téléchargées
- `ytb-resume index --channel <nom>` - Indexer les transcriptions dans ChromaDB
- `ytb-resume query "<question>" --channel <nom>` - Interroger via RAG
- `ytb-resume search "<texte>" --channel <nom>` - Recherche sémantique sans AI
- `ytb-resume stats --channel <nom>` - Statistiques de l'index
- `ytb-resume group <create|add|remove|list|show>` - Gérer les groupes de chaînes

## Architecture

### Stack technique
- **Python 3.11+** avec `uv` comme gestionnaire de packages
- **Typer + Rich** pour le CLI
- **ChromaDB** pour le stockage vectoriel
- **sentence-transformers** pour les embeddings (all-MiniLM-L6-v2)
- **Anthropic Claude / Google Gemini** pour le RAG
- **yt-dlp + youtube-transcript-api** pour l'extraction YouTube
- **MLX-Whisper** (optionnel) pour transcription GPU Metal sur Apple Silicon

### Structure des modules
- **src/ytb_channel_resume/cli.py** - Point d'entrée CLI, commandes Typer
- **src/ytb_channel_resume/youtube/** - Extraction YouTube (channel, transcript, downloader)
- **src/ytb_channel_resume/indexing/** - Chunking, embeddings, vectorstore ChromaDB
- **src/ytb_channel_resume/ai/** - Providers AI (Claude, Gemini) et RAG engine
- **src/ytb_channel_resume/core/** - Config, exceptions, gestion des groupes

### Structure des données
- `data/channels/<nom>/transcripts/*.json` - Transcriptions JSON par vidéo
- `data/channels/<nom>/chromadb/` - Base vectorielle ChromaDB
- `data/groups.json` - Configuration des groupes de chaînes

## Conventions de code

### Style
- **Indentation**: 4 espaces (standard Python)
- **Imports**: Utiliser des imports relatifs dans le package (`.youtube.channel`)
- **Docstrings**: Triple guillemets français, format Google
- **Types**: Annotations de type obligatoires (Python 3.11+ syntax: `list[str]`, `dict[str, Any]`)

### Patterns importants
- **Dataclasses** pour les modèles de données (`Transcript`, `TranscriptChunk`, `Citation`)
- **ABC** pour les interfaces abstraites (`AIProvider`)
- **Typer** avec `Annotated` pour les options CLI
- **Rich** pour l'affichage console (Progress, Table, Panel, Console)

## Points d'attention

### Encodage Unicode (macOS)
- **CRITICAL**: macOS utilise NFD pour les noms de fichiers, les entrées utilisateur sont en NFC
- **ALWAYS** normaliser avec `unicodedata.normalize("NFC", ...)` avant comparaison de chaînes contenant des accents
- Voir `_resolve_channel()` dans cli.py pour l'exemple

### Variables d'environnement
- `ANTHROPIC_API_KEY` - Clé API Claude
- `GOOGLE_API_KEY` - Clé API Gemini
- `YTB_DEFAULT_PROVIDER` - Provider par défaut (claude/gemini)
- `YTB_DATA_DIR` - Répertoire de données (défaut: ./data)

### Modèles AI disponibles
```python
# Claude 4.5
"opus": "claude-opus-4-5-20251101"
"sonnet": "claude-sonnet-4-5-20250929"  # défaut
"haiku": "claude-haiku-4-5-20251001"

# Gemini
"flash": "gemini-2.5-flash"  # défaut
"pro": "gemini-3-pro-preview"
```

## Workflow de développement

1. **Après modification de fichiers Python**: `uv run ruff check . && uv run ruff format .`
2. **Tester les commandes CLI**: `uv run ytb-resume <command>`
3. **Ajouter une dépendance**: Modifier `pyproject.toml` puis `uv sync`
