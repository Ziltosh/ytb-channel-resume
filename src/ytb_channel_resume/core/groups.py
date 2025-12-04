"""Gestion des groupes de chaînes."""

from pathlib import Path
import json
from dataclasses import dataclass, field


@dataclass
class ChannelGroup:
    """Un groupe de chaînes."""
    name: str
    description: str = ""
    channels: list[str] = field(default_factory=list)  # Liste des noms de chaînes


class GroupManager:
    """Gère les groupes de chaînes."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.config_file = data_dir / "groups.json"
        self._groups: dict[str, ChannelGroup] = {}
        self._load()

    def _load(self) -> None:
        """Charge la configuration des groupes."""
        if self.config_file.exists():
            with open(self.config_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                for name, group_data in data.get("groups", {}).items():
                    self._groups[name] = ChannelGroup(
                        name=name,
                        description=group_data.get("description", ""),
                        channels=group_data.get("channels", [])
                    )

    def _save(self) -> None:
        """Sauvegarde la configuration des groupes."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        data = {
            "groups": {
                name: {
                    "description": group.description,
                    "channels": group.channels
                }
                for name, group in self._groups.items()
            }
        }
        with open(self.config_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def list_groups(self) -> list[ChannelGroup]:
        """Liste tous les groupes."""
        return list(self._groups.values())

    def get_group(self, name: str) -> ChannelGroup | None:
        """Récupère un groupe par son nom."""
        return self._groups.get(name)

    def create_group(self, name: str, description: str = "") -> ChannelGroup:
        """Crée un nouveau groupe."""
        if name in self._groups:
            raise ValueError(f"Le groupe '{name}' existe déjà")

        group = ChannelGroup(name=name, description=description)
        self._groups[name] = group
        self._save()
        return group

    def delete_group(self, name: str) -> bool:
        """Supprime un groupe."""
        if name not in self._groups:
            return False

        del self._groups[name]
        self._save()
        return True

    def add_channel_to_group(self, group_name: str, channel_name: str) -> bool:
        """Ajoute une chaîne à un groupe."""
        group = self._groups.get(group_name)
        if not group:
            return False

        if channel_name not in group.channels:
            group.channels.append(channel_name)
            self._save()
        return True

    def remove_channel_from_group(self, group_name: str, channel_name: str) -> bool:
        """Retire une chaîne d'un groupe."""
        group = self._groups.get(group_name)
        if not group or channel_name not in group.channels:
            return False

        group.channels.remove(channel_name)
        self._save()
        return True

    def get_channels_dirs(self, group_name: str) -> list[Path]:
        """Retourne les répertoires des chaînes d'un groupe."""
        group = self._groups.get(group_name)
        if not group:
            return []

        channels_dir = self.data_dir / "channels"
        dirs = []
        for channel_name in group.channels:
            channel_path = channels_dir / channel_name
            if channel_path.exists():
                dirs.append(channel_path)
        return dirs
