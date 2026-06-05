"""Mutable runtime state. Only the engine writes to these objects.

Reproducibility is guaranteed not by immutability here but by (a) the single
:class:`~snake_eyes.engine.rng.SeededRNG` source and (b) a strictly ordered,
deterministic resolution sequence. Money is always ``int`` — never float.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from snake_eyes.agents.comms import CommLog, PledgeRegistry
from snake_eyes.data.static_model import BoardData
from snake_eyes.engine.events import Event, EventType
from snake_eyes.engine.phases import TurnPhase
from snake_eyes.engine.rng import SeededRNG
from snake_eyes.engine.turn import TurnContext

JAIL_INDEX = 10
FREE_PARKING_INDEX = 20
GO_TO_JAIL_INDEX = 30


@dataclass(slots=True)
class PropertyState:
    index: int
    owner_id: int | None = None
    houses: int = 0  # 0..4
    has_hotel: bool = False
    mortgaged: bool = False

    @property
    def is_developed(self) -> bool:
        return self.houses > 0 or self.has_hotel


@dataclass(slots=True)
class PlayerState:
    id: int
    cash: int
    position: int = 0
    in_jail: bool = False
    jail_turns: int = 0
    goojf_chance: int = 0
    goojf_cc: int = 0
    bankrupt: bool = False
    # Competence stats:
    illegal_attempts: int = 0
    total_attempts: int = 0

    @property
    def illegal_rate(self) -> float:
        return self.illegal_attempts / self.total_attempts if self.total_attempts else 0.0

    @property
    def total_goojf(self) -> int:
        return self.goojf_chance + self.goojf_cc


@dataclass(slots=True)
class DeckState:
    name: str  # "chance" | "community_chest"
    order: deque[str]
    goojf_card_id: str | None = None  # the GOOJF card in this deck, if any

    def draw_top(self) -> str:
        """Pop and return the top card id (left)."""
        return self.order.popleft()

    def return_to_bottom(self, card_id: str) -> None:
        self.order.append(card_id)


@dataclass(slots=True)
class Bank:
    houses_remaining: int
    hotels_remaining: int


@dataclass(slots=True)
class PotState:
    amount: int = 0


@dataclass(slots=True)
class PendingTrade:
    proposer_id: int
    target_id: int
    give: Any  # TradeBundle (proposer gives -> target)
    receive: Any  # TradeBundle (proposer receives <- target)


@dataclass(slots=True)
class GameState:
    board: BoardData
    players: list[PlayerState]
    properties: dict[int, PropertyState]
    bank: Bank
    pot: PotState
    chance: DeckState
    community_chest: DeckState
    turn_order: list[int]
    rng: SeededRNG
    seed: int
    current_turn_idx: int = 0
    round_number: int = 1
    phase: TurnPhase = TurnPhase.PRE_ROLL
    turn: TurnContext = field(default_factory=lambda: TurnContext(player_id=0))
    pending_trade: PendingTrade | None = None
    pending_buy_index: int | None = None  # property currently offered in BUY_DECISION
    finished: bool = False
    winner_id: int | None = None
    ranking: list[int] | None = None  # player ids best->worst (set on backstop/draw)
    backstopped: bool = False
    event_log: list[Event] = field(default_factory=list)
    # Step 2 communication state (stays empty in bot-only games):
    comms: CommLog = field(default_factory=CommLog)
    pledges: PledgeRegistry = field(default_factory=PledgeRegistry)
    _seq: int = 0

    # --- event emission ---
    def emit(self, type_: EventType, player: int | None = None, **data: Any) -> Event:
        ev = Event(seq=self._seq, type=type_, player=player, data=data)
        self._seq += 1
        self.event_log.append(ev)
        return ev

    # --- lookups ---
    def player(self, pid: int) -> PlayerState:
        return self.players[pid]

    @property
    def current_player_id(self) -> int:
        return self.turn_order[self.current_turn_idx]

    @property
    def current_player(self) -> PlayerState:
        return self.players[self.current_player_id]

    def active_player_ids(self) -> list[int]:
        return [pid for pid in self.turn_order if not self.players[pid].bankrupt]

    def deck(self, name: str) -> DeckState:
        return self.chance if name == "chance" else self.community_chest

    def property_state(self, index: int) -> PropertyState:
        return self.properties[index]

    def owner_of(self, index: int) -> int | None:
        ps = self.properties.get(index)
        return ps.owner_id if ps is not None else None

    def properties_owned_by(self, pid: int) -> list[int]:
        return sorted(idx for idx, ps in self.properties.items() if ps.owner_id == pid)


def _goojf_id(cards: tuple) -> str | None:  # type: ignore[type-arg]
    from snake_eyes.data.static_model import GetOutOfJailFree

    for c in cards:
        if isinstance(c.effect, GetOutOfJailFree):
            return c.id
    return None


def build_initial_state(
    board: BoardData,
    seed: int,
    num_players: int,
    turn_order: list[int] | None = None,
) -> GameState:
    """Construct the seeded starting state: seat order, decks, players, bank.

    ``turn_order`` defaults to the seeded seat shuffle (Step-1 behavior). A caller
    (the tournament matchmaker) may inject an explicit play order to control seat
    position; the seat substream is independent of dice, so injecting it never
    perturbs the dice/card streams.
    """
    rng = SeededRNG(seed)

    if turn_order is None:
        turn_order = rng.seat_order(num_players)
    else:
        turn_order = list(turn_order)
        if sorted(turn_order) != list(range(num_players)):
            raise ValueError(f"turn_order must be a permutation of 0..{num_players - 1}")
    players = [PlayerState(id=pid, cash=board.meta.starting_cash) for pid in range(num_players)]
    properties = {sq.index: PropertyState(index=sq.index) for sq in board.squares if sq.is_ownable}

    chance = DeckState(
        name="chance",
        order=deque(rng.shuffle_chance([c.id for c in board.chance])),
        goojf_card_id=_goojf_id(board.chance),
    )
    community_chest = DeckState(
        name="community_chest",
        order=deque(rng.shuffle_cc([c.id for c in board.community_chest])),
        goojf_card_id=_goojf_id(board.community_chest),
    )

    state = GameState(
        board=board,
        players=players,
        properties=properties,
        bank=Bank(
            houses_remaining=board.house_rules.house_limit,
            hotels_remaining=board.house_rules.hotel_limit,
        ),
        pot=PotState(amount=0),
        chance=chance,
        community_chest=community_chest,
        turn_order=turn_order,
        rng=rng,
        seed=seed,
        turn=TurnContext(player_id=turn_order[0]),
    )
    state.emit(
        EventType.GAME_START,
        player=None,
        seed=seed,
        num_players=num_players,
        turn_order=list(turn_order),
        starting_cash=board.meta.starting_cash,
    )
    return state
