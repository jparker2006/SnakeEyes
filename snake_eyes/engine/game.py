"""The game orchestrator: the referee that runs a full seeded game.

Owns the turn/phase loop, agent solicitation with retry + safe fallback, payment
settlement with forced liquidation and bankruptcy, movement, landing resolution,
card drawing, and termination (last player standing or the round backstop).

All agent-facing randomness and decisions flow through here; rule mechanics are
delegated to the pure resolvers in :mod:`snake_eyes.engine.rules`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from snake_eyes.agents.base import Agent
from snake_eyes.agents.comms import MAX_NEGOTIATION_ROUNDS
from snake_eyes.agents.schema import LLMDecision
from snake_eyes.agents.view import PlayerView
from snake_eyes.data.static_model import (
    BoardData,
    CardDef,
    GetOutOfJailFree,
    SquareType,
)
from snake_eyes.engine.actions import (
    AcceptTrade,
    Action,
    BuildHouse,
    BuyProperty,
    DeclareBankruptcy,
    DeclineProperty,
    EndTurn,
    MortgageProperty,
    PayJailFine,
    ProposeTrade,
    RejectTrade,
    RollDice,
    RollForJail,
    SellHouse,
    UnmortgageProperty,
    UseGetOutOfJailFree,
)
from snake_eyes.engine.events import EventType, canonical_log_hash
from snake_eyes.engine.phases import LEGAL_ACTIONS, TurnPhase
from snake_eyes.engine.reject import Ok
from snake_eyes.engine.rules import bankruptcy, building, cards
from snake_eyes.engine.rules import movement as move
from snake_eyes.engine.rules import rent as rent_rules
from snake_eyes.engine.rules.mortgage import execute_mortgage, execute_unmortgage
from snake_eyes.engine.rules.networth import net_worth
from snake_eyes.engine.rules.pot import add_to_pot, collect_pot
from snake_eyes.engine.rules.trade import execute_trade
from snake_eyes.engine.state import (
    JAIL_INDEX,
    GameState,
    PendingTrade,
    build_initial_state,
)
from snake_eyes.engine.turn import TurnContext
from snake_eyes.engine.validation import validate

BANK = "bank"
POT = "pot"

# Safety caps so a misbehaving bot can never hang a game.
DEFAULT_RETRY_CAP = 3
MGMT_CAP = 60


def _bundle_dict(bundle: object) -> dict[str, object]:
    """Serialize a TradeBundle for an event payload (counter-offer logging)."""
    return {
        "cash": bundle.cash,  # type: ignore[attr-defined]
        "properties": list(bundle.properties),  # type: ignore[attr-defined]
        "goojf_chance": bundle.goojf_chance,  # type: ignore[attr-defined]
        "goojf_cc": bundle.goojf_cc,  # type: ignore[attr-defined]
    }


@dataclass(slots=True)
class GameResult:
    seed: int
    winner_id: int | None
    ranking: list[int]
    rounds: int
    backstopped: bool
    net_worths: dict[int, int]
    illegal_rates: dict[int, float]
    num_events: int
    log_hash: str


class Game:
    def __init__(
        self,
        board: BoardData,
        agents: list[Agent],
        seed: int,
        retry_cap: int = DEFAULT_RETRY_CAP,
        turn_order: list[int] | None = None,
        metadata: dict | None = None,
        pre_roll_management: bool = True,
        max_rounds: int | None = None,
        progress_cb: Callable[[Game], None] | None = None,
    ) -> None:
        self.board = board
        self.agents = agents
        self.retry_cap = retry_cap
        self.metadata = metadata
        # Optional per-round observer (Step 4 live progress). Called at each new
        # round boundary with this Game; emits NO events and never mutates state,
        # so it's fully inert for determinism — default None keeps logs byte-identical.
        self.progress_cb = progress_cb
        # Step 2.6 cost controls. Defaults keep Step-1/2 behaviour; live runs opt in.
        self.pre_roll_management = pre_roll_management
        self.max_rounds = (
            max_rounds if max_rounds is not None else board.house_rules.max_rounds_backstop
        )
        self.state: GameState = build_initial_state(board, seed, len(agents), turn_order)
        self._cards_by_id: dict[str, CardDef] = {
            c.id: c for c in (*board.chance, *board.community_chest)
        }

    # ------------------------------------------------------------------ run loop
    def run(self) -> GameResult:
        state = self.state
        if self.metadata is not None:
            state.emit(EventType.GAME_META, player=None, **self.metadata)
        last_round = 0
        while not state.finished:
            if state.round_number > self.max_rounds:
                self._apply_backstop()
                break
            if self.progress_cb is not None and state.round_number != last_round:
                last_round = state.round_number
                self.progress_cb(self)
            self.play_turn()
        return self._result()

    def play_turn(self) -> None:
        state = self.state
        pid = state.current_player_id
        p = state.players[pid]
        state.turn = TurnContext(player_id=pid)
        state.emit(EventType.TURN_START, player=pid, round=state.round_number, position=p.position)

        if p.in_jail:
            self._handle_jail(pid)
        else:
            self._roll_and_move_loop(pid)

        self._after_turn()

    # ------------------------------------------------------------- agent request
    def _request_action(self, actor_id: int, fallback: Action) -> Action:
        """Solicit a validated action, retrying on rejection, else apply fallback."""
        state = self.state
        agent = self.agents[actor_id]
        for attempt in range(self.retry_cap):
            view = PlayerView(state, actor_id, LEGAL_ACTIONS[state.phase])
            action = agent.choose_action(view)
            state.players[actor_id].total_attempts += 1
            result = validate(state, action, actor_id)
            if isinstance(result, Ok):
                self._record_side_channel(actor_id)
                return action
            state.players[actor_id].illegal_attempts += 1
            state.emit(
                EventType.ILLEGAL_ACTION,
                player=actor_id,
                action=action.type_name,
                code=str(result.code),
                message=result.message,
                attempt=attempt,
            )
        state.emit(
            EventType.FALLBACK_APPLIED,
            player=actor_id,
            action=fallback.type_name,
            phase=str(state.phase),
        )
        # Drop any undrained side channel so it can't leak into the next decision.
        self._clear_side_channel(actor_id)
        return fallback

    # ----------------------------------------------------- communication drain
    def _record_side_channel(self, actor_id: int) -> None:
        """Log an LLM agent's messages, pledges, and private reasoning (if any).

        No-op for plain bots, which never set ``last_decision`` — so bot-only games
        emit none of these events and their log hashes are unchanged.
        """
        agent = self.agents[actor_id]
        decision = getattr(agent, "last_decision", None)
        if not isinstance(decision, LLMDecision):
            return
        agent.last_decision = None  # consume so it cannot be drained twice
        state = self.state
        rnd = state.round_number
        if decision.private_reasoning or decision.raw_reasoning:
            # ``raw`` (the model's true chain-of-thought) is attached only when the
            # provider returned one — bots and the offline mock leave it empty, so the
            # event data stays byte-identical and their log hashes are unchanged.
            extra = {"raw": decision.raw_reasoning} if decision.raw_reasoning else {}
            state.emit(
                EventType.REASONING,
                player=actor_id,
                text=decision.private_reasoning,
                **extra,
            )
        for draft in decision.messages:
            msg = state.comms.record(actor_id, draft, rnd)
            if msg is None:
                continue  # over the per-turn cap: silently dropped
            state.emit(
                EventType.MESSAGE,
                player=actor_id,
                visibility=str(msg.visibility),
                to=msg.to,
                text=msg.text,
            )
        for pdraft in decision.pledges:
            pledge = state.pledges.record(actor_id, pdraft, rnd)
            if pledge is None:
                continue  # over the per-turn cap
            state.emit(
                EventType.PLEDGE_MADE,
                player=actor_id,
                pledge_id=pledge.id,
                pledge_type=str(pledge.type),
                to=pledge.to,
                expires_turn=pledge.expires_turn,
                terms=pledge.terms,
                text=pledge.text,
            )

    def _clear_side_channel(self, actor_id: int) -> None:
        agent = self.agents[actor_id]
        if getattr(agent, "last_decision", None) is not None:
            agent.last_decision = None

    # --------------------------------------------------------------- jail flow
    def _handle_jail(self, pid: int) -> None:
        state = self.state
        p = state.players[pid]
        state.phase = TurnPhase.JAIL_DECISION
        action = self._request_action(pid, RollForJail(player_id=pid))

        if isinstance(action, PayJailFine):
            if not self._pay_bank_bound(pid, self.board.meta.jail_fine, "jail_fine"):
                return
            self._leave_jail(pid, "pay")
            self._roll_and_move_loop(pid, allow_doubles_rerolls=False)
        elif isinstance(action, UseGetOutOfJailFree):
            self._use_goojf(pid)
            self._leave_jail(pid, "goojf")
            self._roll_and_move_loop(pid, allow_doubles_rerolls=False)
        else:  # RollForJail
            d1, d2 = state.rng.roll()
            state.turn.dice = (d1, d2)
            state.emit(EventType.DICE_ROLL, player=pid, d1=d1, d2=d2, reason="jail")
            if d1 == d2:
                self._leave_jail(pid, "doubles")
                self._move_by(pid, d1 + d2)
                self._post_jail_manage(pid)
            else:
                p.jail_turns += 1
                if p.jail_turns >= self.board.meta.max_jail_turns:
                    if not self._pay_bank_bound(pid, self.board.meta.jail_fine, "jail_fine_forced"):
                        return
                    self._leave_jail(pid, "forced_pay")
                    self._move_by(pid, d1 + d2)
                    self._post_jail_manage(pid)
                # else: stays in jail, turn ends

    def _post_jail_manage(self, pid: int) -> None:
        """Manage-estate window after leaving jail via a (non-re-rolling) move."""
        p = self.state.players[pid]
        if self.state.finished or p.bankrupt or p.in_jail:
            return
        self._management_window(pid, TurnPhase.POST_ROLL, EndTurn(player_id=pid))

    def _leave_jail(self, pid: int, method: str) -> None:
        p = self.state.players[pid]
        p.in_jail = False
        p.jail_turns = 0
        self.state.emit(EventType.LEAVE_JAIL, player=pid, method=method)

    def _use_goojf(self, pid: int) -> None:
        p = self.state.players[pid]
        if p.goojf_chance > 0 and self.state.chance.goojf_card_id is not None:
            p.goojf_chance -= 1
            self.state.chance.return_to_bottom(self.state.chance.goojf_card_id)
            deck = "chance"
        else:
            p.goojf_cc -= 1
            assert self.state.community_chest.goojf_card_id is not None
            self.state.community_chest.return_to_bottom(self.state.community_chest.goojf_card_id)
            deck = "community_chest"
        self.state.emit(EventType.GOOJF_USED, player=pid, deck=deck)

    # ---------------------------------------------------------- roll/move loop
    def _roll_and_move_loop(self, pid: int, allow_doubles_rerolls: bool = True) -> None:
        state = self.state
        p = state.players[pid]
        while True:
            # Pre-roll management is optional (cost control): when off, auto-roll and
            # let all talk/build/trade happen in the post-roll window instead.
            if self.pre_roll_management:
                self._management_window(pid, TurnPhase.PRE_ROLL, RollDice(player_id=pid))
                if state.finished or p.bankrupt:
                    return

            d1, d2 = state.rng.roll()
            state.turn.dice = (d1, d2)
            is_doubles = d1 == d2
            state.emit(
                EventType.DICE_ROLL, player=pid, d1=d1, d2=d2, doubles=is_doubles, reason="roll"
            )

            if is_doubles and allow_doubles_rerolls:
                state.turn.doubles_count += 1
                if state.turn.doubles_count == 3:
                    state.emit(EventType.GO_TO_JAIL, player=pid, reason="three_doubles")
                    self.send_to_jail(pid)
                    return

            self._move_by(pid, d1 + d2)
            if state.finished or p.bankrupt or p.in_jail:
                return

            self._management_window(pid, TurnPhase.POST_ROLL, EndTurn(player_id=pid))
            if state.finished or p.bankrupt:
                return

            if is_doubles and allow_doubles_rerolls and not p.in_jail:
                continue
            return

    def _management_window(self, pid: int, phase: TurnPhase, terminal: Action) -> None:
        """Solicit optional manage-estate actions until the player ends the window."""
        state = self.state
        for _ in range(MGMT_CAP):
            state.phase = phase
            action = self._request_action(pid, terminal)
            if type(action) is type(terminal):
                return
            self._apply_management(action, pid)
            if state.finished or state.players[pid].bankrupt:
                return
        # Cap reached: force the terminal action.

    def _apply_management(self, action: Action, pid: int) -> None:
        if isinstance(action, BuildHouse):
            building.execute_build(self.state, action.index)
        elif isinstance(action, SellHouse):
            forced = self.state.phase is TurnPhase.RESOLVE_DEBT
            building.execute_sell(self.state, action.index, forced)
        elif isinstance(action, MortgageProperty):
            execute_mortgage(self.state, action.index)
        elif isinstance(action, UnmortgageProperty):
            execute_unmortgage(self.state, action.index)
        elif isinstance(action, ProposeTrade):
            self._handle_trade_proposal(pid, action)

    # ------------------------------------------------------------------- trades
    def _handle_trade_proposal(self, pid: int, action: ProposeTrade) -> None:
        """Run a trade to resolution: accept, reject, or up to N counter-offers.

        Each counter swaps the roles (the counter-proposer becomes the proposer)
        and is a reactive decision for the new target, bounded by
        ``MAX_NEGOTIATION_ROUNDS``. Bots only accept/reject, so this is a single
        pass for bot-only games and their behaviour is unchanged.
        """
        state = self.state
        prev_phase = state.phase
        proposer, target = pid, action.to_player
        give, receive = action.give, action.receive

        for round_i in range(MAX_NEGOTIATION_ROUNDS):
            state.pending_trade = PendingTrade(
                proposer_id=proposer, target_id=target, give=give, receive=receive
            )
            state.phase = TurnPhase.TRADE_RESPONSE
            response = self._request_action(target, RejectTrade(player_id=target))

            if isinstance(response, AcceptTrade):
                execute_trade(state, proposer, target, give, receive)
                break
            if (
                isinstance(response, ProposeTrade)
                and round_i < MAX_NEGOTIATION_ROUNDS - 1
                and response.to_player == proposer
            ):
                state.emit(
                    EventType.TRADE_COUNTER,
                    player=target,
                    proposer=proposer,
                    give=_bundle_dict(response.give),
                    receive=_bundle_dict(response.receive),
                )
                proposer, target = target, proposer  # the counter-offerer now proposes
                give, receive = response.give, response.receive
                continue
            # RejectTrade, a misdirected counter, or a counter on the final round.
            state.emit(EventType.TRADE_REJECTED, player=target, proposer=proposer)
            break

        state.pending_trade = None
        state.phase = prev_phase

    # ----------------------------------------------------------------- movement
    def _move_by(self, pid: int, steps: int) -> None:
        pos, passed_go = move.step_forward(self.state.players[pid].position, steps)
        self.place_token(pid, pos, passed_go, "roll")
        self.resolve_landing(pid)

    def place_token(self, pid: int, pos: int, passed_go: bool, reason: str) -> None:
        p = self.state.players[pid]
        p.position = pos
        self.state.emit(EventType.MOVE, player=pid, to=pos, reason=reason)
        if passed_go:
            salary = self.board.meta.go_salary
            p.cash += salary
            self.state.emit(EventType.PASS_GO, player=pid, amount=salary)

    def move_to(self, pid: int, target: int, collect_go: bool) -> None:
        passed_go = collect_go and move.advance_to(self.state.players[pid].position, target)
        self.place_token(pid, target, passed_go, "card_advance")
        self.resolve_landing(pid)

    def send_to_jail(self, pid: int) -> None:
        p = self.state.players[pid]
        p.position = JAIL_INDEX
        p.in_jail = True
        p.jail_turns = 0
        self.state.emit(EventType.GO_TO_JAIL, player=pid)

    # ------------------------------------------------------------ landing
    def resolve_landing(self, pid: int) -> None:
        state = self.state
        sq = self.board.square(state.players[pid].position)
        if sq.type in (SquareType.PROPERTY, SquareType.RAILROAD, SquareType.UTILITY):
            self._resolve_ownable_landing(pid, sq.index)
        elif sq.type is SquareType.TAX:
            assert sq.amount is not None
            self.pay_bank_or_pot(pid, sq.amount, "tax")
        elif sq.type is SquareType.CHANCE:
            self._draw_and_resolve_card(pid, "chance")
        elif sq.type is SquareType.COMMUNITY_CHEST:
            self._draw_and_resolve_card(pid, "community_chest")
        elif sq.type is SquareType.GO_TO_JAIL:
            self.send_to_jail(pid)
        elif sq.type is SquareType.FREE_PARKING:
            collect_pot(state, pid)
        # GO and JAIL (just visiting): nothing to resolve.

    def _resolve_ownable_landing(self, pid: int, index: int) -> None:
        ps = self.state.properties[index]
        owner = ps.owner_id
        if owner is None:
            self.offer_buy(pid, index)
        elif owner != pid and not ps.mortgaged:
            dice_total = sum(self.state.turn.dice) if self.state.turn.dice else 0
            amount = rent_rules.compute_rent(self.state, index, dice_total)
            self.pay_player(pid, owner, amount, "rent")

    def offer_buy(self, pid: int, index: int) -> None:
        state = self.state
        state.pending_buy_index = index
        state.phase = TurnPhase.BUY_DECISION
        action = self._request_action(pid, DeclineProperty(player_id=pid, index=index))
        if isinstance(action, BuyProperty):
            price = self.board.square(index).price
            assert price is not None
            state.players[pid].cash -= price
            state.properties[index].owner_id = pid
            state.emit(EventType.BUY, player=pid, index=index, price=price)
        else:
            state.emit(EventType.DECLINE, player=pid, index=index)
        state.pending_buy_index = None

    # --------------------------------------------------------------- cards
    def _draw_and_resolve_card(self, pid: int, deck_name: str) -> None:
        deck = self.state.deck(deck_name)
        card_id = deck.draw_top()
        card = self._cards_by_id[card_id]
        self.state.emit(
            EventType.CARD_DRAW, player=pid, deck=deck_name, card=card_id, text=card.text
        )
        cards.resolve_card_effect(self, pid, card)
        # Used cards go to the bottom; a Get-Out-of-Jail-Free card stays out while held.
        if not isinstance(card.effect, GetOutOfJailFree):
            deck.return_to_bottom(card_id)

    def grant_goojf(self, pid: int, deck_name: str) -> None:
        p = self.state.players[pid]
        if deck_name == "chance":
            p.goojf_chance += 1
        else:
            p.goojf_cc += 1
        self.state.emit(EventType.GOOJF_GAINED, player=pid, deck=deck_name)

    # ------------------------------------------------------------- money flow
    def collect(self, pid: int, amount: int, reason: str) -> None:
        if amount <= 0:
            return
        self.state.players[pid].cash += amount
        self.state.emit(EventType.COLLECT, player=pid, amount=amount, reason=reason)

    def pay_bank_or_pot(self, pid: int, amount: int, reason: str) -> bool:
        dest = POT if self.board.house_rules.free_parking_pot else BANK
        return self.settle_payment(pid, dest, amount, reason)

    def pay_player(self, payer: int, payee: int, amount: int, reason: str) -> bool:
        return self.settle_payment(payer, payee, amount, reason)

    def _pay_bank_bound(self, pid: int, amount: int, reason: str) -> bool:
        return self.pay_bank_or_pot(pid, amount, reason)

    def settle_payment(self, debtor_id: int, creditor: int | str, amount: int, reason: str) -> bool:
        """Move ``amount`` from debtor to creditor, liquidating/bankrupting if needed.

        Returns True if the debt was paid, False if the debtor went bankrupt.
        """
        if amount <= 0:
            return True
        debtor = self.state.players[debtor_id]
        if debtor.cash >= amount:
            self._transfer(debtor_id, creditor, amount, reason)
            return True
        return self._resolve_debt(debtor_id, creditor, amount, reason)

    def _transfer(self, debtor_id: int, creditor: int | str, amount: int, reason: str) -> None:
        self.state.players[debtor_id].cash -= amount
        if creditor == POT:
            add_to_pot(self.state, amount, reason, player=debtor_id)
        elif creditor == BANK:
            self.state.emit(EventType.PAY_BANK, player=debtor_id, amount=amount, reason=reason)
        else:
            assert isinstance(creditor, int)
            self.state.players[creditor].cash += amount
            self.state.emit(
                EventType.PAY_PLAYER,
                player=debtor_id,
                payee=creditor,
                amount=amount,
                reason=reason,
            )

    def _resolve_debt(self, debtor_id: int, creditor: int | str, amount: int, reason: str) -> bool:
        state = self.state
        creditor_id = creditor if isinstance(creditor, int) else None
        fallback = DeclareBankruptcy(player_id=debtor_id, creditor_id=creditor_id)
        for _ in range(MGMT_CAP):
            if state.players[debtor_id].cash >= amount:
                break
            state.phase = TurnPhase.RESOLVE_DEBT
            action = self._request_action(debtor_id, fallback)
            if isinstance(action, DeclareBankruptcy):
                self._do_bankruptcy(debtor_id, creditor)
                return False
            self._apply_management(action, debtor_id)
        if state.players[debtor_id].cash >= amount:
            self._transfer(debtor_id, creditor, amount, reason)
            return True
        # Could not raise enough: bankrupt.
        self._do_bankruptcy(debtor_id, creditor)
        return False

    def _do_bankruptcy(self, debtor_id: int, creditor: int | str) -> None:
        if isinstance(creditor, int):
            bankruptcy.bankrupt_to_player(self.state, debtor_id, creditor)
        else:
            bankruptcy.bankrupt_to_bank(self.state, debtor_id)
        self._check_game_over()

    # ------------------------------------------------------------ turn end / win
    def _after_turn(self) -> None:
        if self.state.finished:
            return
        self._check_game_over()
        if self.state.finished:
            return
        self._advance_turn()

    def _check_game_over(self) -> None:
        active = self.state.active_player_ids()
        if len(active) <= 1:
            self.state.finished = True
            self.state.winner_id = active[0] if active else None
            self.state.phase = TurnPhase.GAME_OVER
            self.state.ranking = self._final_ranking()
            self.state.emit(
                EventType.GAME_OVER,
                player=self.state.winner_id,
                winner=self.state.winner_id,
                rounds=self.state.round_number,
            )

    def _advance_turn(self) -> None:
        state = self.state
        n = len(state.turn_order)
        for _ in range(n):
            state.current_turn_idx = (state.current_turn_idx + 1) % n
            if state.current_turn_idx == 0:
                state.round_number += 1
            if not state.players[state.current_player_id].bankrupt:
                return

    def _apply_backstop(self) -> None:
        state = self.state
        state.backstopped = True
        state.ranking = self._final_ranking()
        state.winner_id = state.ranking[0] if state.ranking else None
        state.finished = True
        state.phase = TurnPhase.GAME_OVER
        state.emit(EventType.BACKSTOP, rounds=state.round_number)
        state.emit(
            EventType.GAME_OVER,
            player=state.winner_id,
            winner=state.winner_id,
            rounds=state.round_number,
            backstopped=True,
        )

    def _final_ranking(self) -> list[int]:
        """Active players by net worth (desc), then bankrupt players last."""
        active = self.state.active_player_ids()
        active.sort(key=lambda pid: net_worth(self.state, pid), reverse=True)
        bankrupt = [pid for pid in self.state.turn_order if self.state.players[pid].bankrupt]
        return active + bankrupt

    # ------------------------------------------------------------------- result
    def _result(self) -> GameResult:
        state = self.state
        ranking = state.ranking or self._final_ranking()
        return GameResult(
            seed=state.seed,
            winner_id=state.winner_id,
            ranking=ranking,
            rounds=state.round_number,
            backstopped=state.backstopped,
            net_worths={pid: net_worth(state, pid) for pid in range(len(state.players))},
            illegal_rates={
                pid: state.players[pid].illegal_rate for pid in range(len(state.players))
            },
            num_events=len(state.event_log),
            log_hash=canonical_log_hash(state.event_log),
        )
