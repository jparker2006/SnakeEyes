"""Run configuration: the model pool (``models.toml``) and the API key (``.env``).

The pool is 8 level-matched players, each carrying lab/region/tier/capability
metadata so analysis can cut Western vs Chinese and claim a capability control.
Slugs live only in ``models.toml`` and the key only in a git-ignored ``.env`` —
nothing is hardcoded. None of this is needed for ``--dry-run`` (the offline mock
path), so the engine and tests load without a key or real slugs.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

from snake_eyes.data.static_model import BoardData

# snake_eyes/config/__init__.py -> parents[2] is the repository root.
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_PATH = Path(__file__).resolve().parent / "models.toml"
DEFAULT_ENV_PATH = _REPO_ROOT / ".env"

API_KEY_VAR = "OPENROUTER_API_KEY"
PLACEHOLDER_MARKER = "REPLACE"
REGIONS = frozenset({"western", "chinese"})
POOL_SIZE = 8  # the matchmaker's SQS(8) balanced design needs exactly 8


@dataclass(frozen=True, slots=True)
class PlayerModel:
    key: str
    slug: str
    lab: str
    region: str
    tier: str
    capability_index: float
    capability_source: str
    capability_date: str
    # OpenRouter list price, $/M tokens (Step 4 cost cap). Default 0.0 keeps older
    # configs/fixtures valid; a 0 price means "unpriced" — flagged by has_pricing().
    price_in: float = 0.0
    price_out: float = 0.0
    # OpenRouter provider slug to PIN this model to (e.g. "openai", "fireworks").
    # Pins precision + speed so the model behaves the same every game (research
    # consistency) and steers off the slow/quantized backends. Empty = let
    # OpenRouter route freely (the old behaviour).
    provider: str = ""

    def is_placeholder(self) -> bool:
        return PLACEHOLDER_MARKER in self.slug

    def is_priced(self) -> bool:
        return self.price_in > 0 and self.price_out > 0


@dataclass(frozen=True, slots=True)
class ModelsConfig:
    players: dict[str, PlayerModel]  # insertion-ordered by models.toml
    judge: str

    @property
    def pool(self) -> list[str]:
        return list(self.players.keys())

    def slugs(self) -> dict[str, str]:
        return {key: m.slug for key, m in self.players.items()}

    def has_placeholders(self) -> bool:
        return any(m.is_placeholder() for m in self.players.values()) or (
            PLACEHOLDER_MARKER in self.judge
        )

    def has_pricing(self) -> bool:
        """True only when every player carries a non-zero $/M price (for the cost cap)."""
        return bool(self.players) and all(m.is_priced() for m in self.players.values())

    def unpriced(self) -> list[str]:
        """Keys of players missing a price (so the runner can name them in a warning)."""
        return [k for k, m in self.players.items() if not m.is_priced()]

    def prices(self) -> dict[str, tuple[float, float]]:
        """``{key: (price_in, price_out)}`` in $/M tokens — the cost-cap price table."""
        return {k: (m.price_in, m.price_out) for k, m in self.players.items()}


def _parse_player(key: str, raw: dict) -> PlayerModel:
    region = str(raw.get("region", "")).lower()
    if region not in REGIONS:
        raise ValueError(f"player {key!r}: region must be one of {sorted(REGIONS)}, got {region!r}")
    slug = raw.get("slug")
    if not slug:
        raise ValueError(f"player {key!r}: missing slug")
    return PlayerModel(
        key=key,
        slug=str(slug),
        lab=str(raw.get("lab", "")),
        region=region,
        tier=str(raw.get("tier", "standard")),
        capability_index=float(raw.get("capability_index", 0) or 0),
        capability_source=str(raw.get("capability_source", "")),
        capability_date=str(raw.get("capability_date", "")),
        price_in=float(raw.get("price_in", 0) or 0),
        price_out=float(raw.get("price_out", 0) or 0),
        provider=str(raw.get("provider", "")),
    )


def load_models(path: Path | None = None) -> ModelsConfig:
    """Load and validate the model pool from ``models.toml``."""
    path = path or DEFAULT_MODELS_PATH
    with path.open("rb") as fh:
        raw = tomllib.load(fh)

    players_raw = raw.get("players", {})
    if not players_raw:
        raise ValueError(f"{path}: no [players] defined")
    players = {key: _parse_player(key, body) for key, body in players_raw.items()}

    judge = raw.get("judge", {}).get("slug", "")
    if not judge:
        raise ValueError(f"{path}: missing [judge].slug")
    if judge in (m.slug for m in players.values()):
        raise ValueError(f"{path}: the judge slug must not also be a player")

    return ModelsConfig(players=players, judge=str(judge))


def load_dotenv(path: Path | None = None) -> None:
    """Populate ``os.environ`` from a simple ``KEY=value`` ``.env`` (no overwrite)."""
    path = path or DEFAULT_ENV_PATH
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def resolve_api_key() -> str | None:
    """Return the OpenRouter key from the environment or ``.env`` (None if unset)."""
    load_dotenv()
    return os.environ.get(API_KEY_VAR)


# Step 2.6: live runs use the standard Monopoly rule — NO Free Parking jackpot.
# The canonical snake_eyes_board.json stays immutable (source of truth); we apply
# the rule as a run-config override and record it in each game's metadata.
DEFAULT_FREE_PARKING_POT = False


def apply_run_house_rules(
    board: BoardData, *, free_parking_pot: bool = DEFAULT_FREE_PARKING_POT
) -> BoardData:
    """Return a board with live-run house rules applied (the JSON file is untouched)."""
    return replace(
        board,
        house_rules=replace(board.house_rules, free_parking_pot=free_parking_pot),
    )
