"""Team Clash mission selection and ticket-only match preparation."""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Any, Callable, Mapping

from snapbot.live.bepinex_backend import BridgeError


_FACTION_BY_TOKEN = {
    "Avengers": ("Avengers", "TeamUp_Avengers"),
    "BrotherhoodOfMutants": (
        "BrotherhoodOfMutants",
        "TeamUp_BrotherhoodOfMutants",
    ),
    "Brotherhood": (
        "BrotherhoodOfMutants",
        "TeamUp_BrotherhoodOfMutants",
    ),
    "GuardiansOfTheGalaxy": (
        "GuardiansOfTheGalaxy",
        "TeamUp_GuardiansOfTheGalaxy",
    ),
    "Guardians": (
        "GuardiansOfTheGalaxy",
        "TeamUp_GuardiansOfTheGalaxy",
    ),
    "Thunderbolts": ("Thunderbolts", "TeamUp_Thunderbolts"),
    "Webslingers": ("WebSlingers", "TeamUp_WebSlingers"),
    "WebSlingers": ("WebSlingers", "TeamUp_WebSlingers"),
    "XMen": ("XMen", "TeamUp_XMen"),
}
_SORTED_FACTION_TOKENS = sorted(
    _FACTION_BY_TOKEN,
    key=len,
    reverse=True,
)


def _faction_from_def_id(def_id: str) -> tuple[str, str]:
    for token in _SORTED_FACTION_TOKENS:
        if (
            f"CustomGamePlay{token}Decks" in def_id
            or f"CustomGameWin{token}Decks" in def_id
            or f"CustomGamePlay{token}Cards" in def_id
        ):
            return _FACTION_BY_TOKEN[token]
    return "", ""


class TeamClashStop(RuntimeError):
    """The requested Team Clash objective has reached a safe stop."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class TeamClashDeckSlot:
    deck_slot_id: str
    deck_id: str
    selected: bool
    is_prebuilt: bool

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "TeamClashDeckSlot":
        return cls(
            deck_slot_id=str(payload.get("deck_slot_id") or ""),
            deck_id=str(payload.get("deck_id") or ""),
            selected=bool(payload.get("selected")),
            is_prebuilt=bool(payload.get("is_prebuilt")),
        )


@dataclass(frozen=True)
class TeamClashDeckGroup:
    def_id: str
    faction_id: str
    equipped_deck_id: str
    slots: tuple[TeamClashDeckSlot, ...] = ()

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "TeamClashDeckGroup":
        raw_slots = payload.get("slots")
        slots = tuple(
            TeamClashDeckSlot.from_payload(item)
            for item in raw_slots
            if isinstance(item, Mapping)
        ) if isinstance(raw_slots, list) else ()
        return cls(
            def_id=str(payload.get("def_id") or ""),
            faction_id=str(payload.get("faction_id") or ""),
            equipped_deck_id=str(payload.get("equipped_deck_id") or ""),
            slots=slots,
        )

    def prebuilt_deck(self) -> TeamClashDeckSlot | None:
        return next(
            (slot for slot in self.slots if slot.is_prebuilt),
            None,
        )


@dataclass(frozen=True)
class TeamClashMission:
    mission_id: str
    def_id: str
    current_progress: int
    required_progress: int
    fulfilled: bool
    claimed: bool
    can_claim: bool
    reward: int
    deck_group_id: str
    faction_id: str

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "TeamClashMission":
        def_id = str(payload.get("def_id") or "")
        faction_id = str(payload.get("faction_id") or "")
        deck_group_id = str(payload.get("deck_group_id") or "")
        if not faction_id or not deck_group_id:
            derived_faction, derived_group = _faction_from_def_id(def_id)
            faction_id = faction_id or derived_faction
            deck_group_id = deck_group_id or derived_group
        return cls(
            mission_id=str(payload.get("mission_id") or ""),
            def_id=def_id,
            current_progress=_as_int(payload.get("current_progress")),
            required_progress=_as_int(payload.get("required_progress")),
            fulfilled=bool(payload.get("fulfilled")),
            claimed=bool(payload.get("claimed")),
            can_claim=bool(payload.get("can_claim")),
            reward=_as_int(payload.get("reward_custom_game_currency")),
            deck_group_id=deck_group_id,
            faction_id=faction_id,
        )

    @property
    def is_unfinished(self) -> bool:
        return (
            self.def_id != "CustomGameWrapperPlaceholder"
            and not self.claimed
            and not self.fulfilled
            and self.current_progress < self.required_progress
        )

    @property
    def remaining(self) -> int:
        return max(0, self.required_progress - self.current_progress)

    @property
    def action_kind(self) -> str:
        if re.match(r"^CustomGamePlay[A-Za-z0-9]+Decks", self.def_id):
            return "play_match"
        if re.match(r"^CustomGameWin[A-Za-z0-9]+Decks", self.def_id):
            return "win_match"
        if re.match(r"^CustomGamePlay[A-Za-z0-9]+Cards", self.def_id):
            return "play_cards"
        return "other"

    @property
    def action_rank(self) -> int:
        return {
            "play_match": 0,
            "win_match": 1,
            "other": 2,
            "play_cards": 3,
        }[self.action_kind]


@dataclass(frozen=True)
class TeamClashMilestone:
    index: int
    reward_id: str
    claimable: bool
    claimed: bool
    requirement_amount: int
    milestone_level: int

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "TeamClashMilestone":
        return cls(
            index=_as_int(payload.get("index")),
            reward_id=str(payload.get("reward_id") or ""),
            claimable=bool(payload.get("claimable")),
            claimed=bool(payload.get("claimed")),
            requirement_amount=_as_int(payload.get("requirement_amount")),
            milestone_level=_as_int(payload.get("milestone_level")),
        )


@dataclass(frozen=True)
class TeamClashState:
    available: bool
    event_name: str
    tickets: int
    ticket_cost: int
    has_enough_tickets: bool
    equipped_deck_group: str
    equipped_deck_id: str
    missions: tuple[TeamClashMission, ...] = ()
    deck_groups: tuple[TeamClashDeckGroup, ...] = ()
    milestones: tuple[TeamClashMilestone, ...] = ()
    reward_track_open: bool = False

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "TeamClashState":
        raw_missions = payload.get("missions")
        missions = tuple(
            TeamClashMission.from_payload(item)
            for item in raw_missions
            if isinstance(item, Mapping)
        ) if isinstance(raw_missions, list) else ()
        raw_groups = payload.get("deck_groups")
        groups = tuple(
            TeamClashDeckGroup.from_payload(item)
            for item in raw_groups
            if isinstance(item, Mapping)
        ) if isinstance(raw_groups, list) else ()
        raw_milestones = payload.get("milestones")
        milestones = tuple(
            TeamClashMilestone.from_payload(item)
            for item in raw_milestones
            if isinstance(item, Mapping)
        ) if isinstance(raw_milestones, list) else ()
        return cls(
            available=bool(payload.get("available")),
            event_name=str(payload.get("event_name") or ""),
            tickets=_as_int(payload.get("tickets")),
            ticket_cost=max(1, _as_int(payload.get("ticket_cost"), 1)),
            has_enough_tickets=bool(payload.get("has_enough_tickets")),
            equipped_deck_group=str(
                payload.get("equipped_deck_group") or ""
            ),
            equipped_deck_id=str(payload.get("equipped_deck_id") or ""),
            missions=missions,
            deck_groups=groups,
            milestones=milestones,
            reward_track_open=bool(payload.get("reward_track_open")),
        )

    def deck_group(self, def_id: str) -> TeamClashDeckGroup | None:
        return next(
            (group for group in self.deck_groups if group.def_id == def_id),
            None,
        )


def select_team_clash_mission(
    missions: tuple[TeamClashMission, ...] | list[TeamClashMission],
) -> TeamClashMission | None:
    unfinished = [
        (index, mission)
        for index, mission in enumerate(missions)
        if mission.is_unfinished
    ]
    if not unfinished:
        return None

    specific = [
        (index, mission)
        for index, mission in unfinished
        if mission.deck_group_id
    ]
    groups: dict[str, list[tuple[int, TeamClashMission]]] = {}
    for index, mission in (specific or unfinished):
        key = mission.deck_group_id or f"__mission__:{mission.mission_id}"
        groups.setdefault(key, []).append((index, mission))

    def group_key(
        item: tuple[str, list[tuple[int, TeamClashMission]]],
    ) -> tuple[int, int, int, int, int]:
        _key, candidates = item
        total_reward = sum(mission.reward for _index, mission in candidates)
        best_action_rank = min(
            mission.action_rank for _index, mission in candidates
        )
        best_reward = max(mission.reward for _index, mission in candidates)
        first_index = min(index for index, _mission in candidates)
        return (
            -total_reward,
            best_action_rank,
            -best_reward,
            first_index,
            len(candidates),
        )

    selected_group, candidates = min(groups.items(), key=group_key)
    if selected_group.startswith("__mission__:"):
        candidates = [
            item
            for item in unfinished
            if not item[1].deck_group_id
        ]
    _index, selected = min(
        candidates,
        key=lambda item: (
            item[1].action_rank,
            -item[1].reward,
            item[1].remaining,
            item[0],
        ),
    )
    return selected


class TeamClashManager:
    """Prepare Team Clash matches without ever purchasing a ticket."""

    def __init__(
        self,
        bridge,
        *,
        on_status: Callable[[str], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        poll_interval: float = 0.5,
        operation_timeout: float = 30.0,
    ) -> None:
        self.bridge = bridge
        self.on_status = on_status or (lambda _message: None)
        self.sleep = sleep
        self.poll_interval = max(0.05, float(poll_interval))
        self.operation_timeout = max(0.1, float(operation_timeout))
        self.state = TeamClashState(
            available=False,
            event_name="",
            tickets=0,
            ticket_cost=1,
            has_enough_tickets=False,
            equipped_deck_group="",
            equipped_deck_id="",
        )
        self.active_mission: TeamClashMission | None = None
        self.events: list[dict[str, Any]] = []

    def _record(self, status: str, **extra: Any) -> None:
        self.events.append(
            {
                "kind": "team_clash",
                "status": status,
                **extra,
            }
        )
        self.on_status(f"team clash: {status}")

    def refresh(self) -> TeamClashState:
        self.state = TeamClashState.from_payload(
            self.bridge.team_clash_state()
        )
        return self.state

    def claim_completed(
        self,
        state: TeamClashState | None = None,
    ) -> list[TeamClashMission]:
        state = state or self.refresh()
        claimed: list[TeamClashMission] = []
        for mission in state.missions:
            if mission.claimed or not mission.can_claim:
                continue
            self.bridge.claim_team_clash_mission(mission.mission_id)
            self._record(
                "claiming",
                mission_id=mission.mission_id,
                def_id=mission.def_id,
                reward=mission.reward,
            )
            deadline = time.monotonic() + self.operation_timeout
            while True:
                state = self.refresh()
                current = next(
                    (
                        item
                        for item in state.missions
                        if item.mission_id == mission.mission_id
                    ),
                    None,
                )
                if (
                    current is None
                    or current.claimed
                    or not current.can_claim
                ):
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "Team Clash reward claim was not confirmed"
                    )
                self.sleep(self.poll_interval)
            claimed.append(mission)
        if claimed:
            self._record(
                "claimed",
                count=len(claimed),
                rewards=sum(item.reward for item in claimed),
            )
        return claimed

    def claim_event_pass_rewards(
        self,
        state: TeamClashState | None = None,
    ) -> list[TeamClashMilestone]:
        state = state or self.refresh()
        claimable = [
            milestone
            for milestone in state.milestones
            if milestone.claimable and not milestone.claimed
        ]
        if not claimable:
            return []
        self._open_event_pass_track()
        claimed: list[TeamClashMilestone] = []
        try:
            for milestone in claimable:
                claim_deadline = time.monotonic() + self.operation_timeout
                while True:
                    try:
                        self.bridge.claim_team_clash_reward(
                            milestone.index
                        )
                        break
                    except BridgeError as exc:
                        if (
                            "cell is not ready"
                            not in str(exc).lower()
                        ):
                            raise
                        if time.monotonic() >= claim_deadline:
                            raise TimeoutError(
                                "Team Clash reward cell did not become ready"
                            ) from exc
                        self.sleep(self.poll_interval)
                self._record(
                    "claiming_reward",
                    index=milestone.index,
                    reward_id=milestone.reward_id,
                    milestone_level=milestone.milestone_level,
                )
                deadline = time.monotonic() + self.operation_timeout
                while True:
                    state = self.refresh()
                    current = next(
                        (
                            item
                            for item in state.milestones
                            if item.index == milestone.index
                        ),
                        None,
                    )
                    if (
                        current is None
                        or current.claimed
                        or not current.claimable
                    ):
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            "Team Clash reward track claim was not confirmed"
                        )
                    self.sleep(self.poll_interval)
                claimed.append(milestone)
        finally:
            self._close_event_pass_track()
        if claimed:
            self._record("claimed_rewards", count=len(claimed))
        return claimed

    def _open_event_pass_track(self) -> None:
        if self.state.reward_track_open:
            return
        self.bridge.click_path(
            "TeamUpModeView(Clone)/Root/TeamUp_EventPassProgressView"
        )
        deadline = time.monotonic() + self.operation_timeout
        while True:
            state = self.refresh()
            if state.reward_track_open:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Team Clash reward track did not open"
                )
            self.sleep(self.poll_interval)

    def _close_event_pass_track(self) -> None:
        self.bridge.close_team_clash_reward_track()
        deadline = time.monotonic() + self.operation_timeout
        while True:
            state = self.refresh()
            if not state.reward_track_open:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Team Clash reward track did not close"
                )
            self.sleep(self.poll_interval)

    def _has_ticket(self, state: TeamClashState) -> bool:
        return (
            state.available
            and state.has_enough_tickets
            and state.tickets >= state.ticket_cost
        )

    def _open_deck_selection(self) -> None:
        rows = self.bridge.ui()
        if not any(
            "TeamUp_FactionSelect(Clone)" in str(row.get("path", ""))
            for row in rows
        ):
            self.bridge.click_path(
                "TeamUp_SelectionFlow/DeckGroupContainer/NotEmpty/"
                "btn_OpenDeckGroupSelection"
            )
        deadline = time.monotonic() + self.operation_timeout
        while True:
            rows = self.bridge.ui()
            if any(
                "TeamUp_FactionSelect(Clone)" in str(row.get("path", ""))
                for row in rows
            ):
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Team Clash deck selection dialog did not open"
                )
            self.sleep(self.poll_interval)

    def _choose_deck_group(self, deck_group_id: str) -> None:
        deadline = time.monotonic() + self.operation_timeout
        while True:
            try:
                self.bridge.select_team_clash_group(deck_group_id)
                return
            except BridgeError as exc:
                if "dialog is not open" not in str(exc).lower():
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "Team Clash faction button did not become ready"
                    ) from exc
                self.sleep(self.poll_interval)

    def _choose_prebuilt_deck(self, deck_group_id: str) -> None:
        deadline = time.monotonic() + self.operation_timeout
        while True:
            try:
                self.bridge.select_team_clash_prebuilt_deck(deck_group_id)
                return
            except BridgeError as exc:
                if "not ready" not in str(exc).lower():
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "Team Clash prebuilt deck tab did not become ready"
                    ) from exc
                self.sleep(self.poll_interval)

    def _confirm_deck_selection(self) -> None:
        self.bridge.click_path(
            "TeamUp_FactionSelect(Clone)/Foreground/Contents/"
            "ConfirmButton/btn_confirm"
        )

    def prepare(self) -> TeamClashMission:
        state = self.refresh()
        if not state.available:
            raise TeamClashStop(
                "team_clash_unavailable",
                "Team Clash event is not active",
            )
        self.claim_completed(state)
        self.claim_event_pass_rewards(self.state)
        state = self.state
        if not self._has_ticket(state):
            self._record("no_tickets", tickets=state.tickets)
            raise TeamClashStop(
                "team_clash_no_tickets",
                "no existing Team Clash ticket is available",
            )

        mission = select_team_clash_mission(state.missions)
        if mission is None:
            self._record("missions_complete")
            raise TeamClashStop(
                "team_clash_missions_complete",
                "all Team Clash missions are complete",
            )
        group_id = mission.deck_group_id or state.equipped_deck_group
        group = state.deck_group(group_id)
        if group is None and not mission.deck_group_id:
            group = next(
                (
                    candidate
                    for candidate in state.deck_groups
                    if candidate.prebuilt_deck() is not None
                ),
                None,
            )
        slot = group.prebuilt_deck() if group is not None else None
        if group is None or slot is None or not slot.deck_id:
            self._record(
                "deck_missing",
                mission_id=mission.mission_id,
                def_id=mission.def_id,
                deck_group_id=group_id,
            )
            raise TeamClashStop(
                "team_clash_no_matching_deck",
                f"no prebuilt deck for {group_id!r}",
            )

        already_equipped = (
            state.equipped_deck_group == group.def_id
            and state.equipped_deck_id == slot.deck_id
        )
        if not already_equipped:
            self._record(
                "selecting",
                mission_id=mission.mission_id,
                def_id=mission.def_id,
                deck_group_id=group.def_id,
                deck_id=slot.deck_id,
                reward=mission.reward,
            )
            self._open_deck_selection()
            self._choose_deck_group(group.def_id)
            self.sleep(self.poll_interval)
            self._choose_prebuilt_deck(group.def_id)
            self._confirm_deck_selection()
            deadline = time.monotonic() + self.operation_timeout
            while True:
                state = self.refresh()
                if (
                    state.equipped_deck_group == group.def_id
                    and state.equipped_deck_id == slot.deck_id
                ):
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "Team Clash deck selection was not confirmed"
                    )
                self.sleep(self.poll_interval)

        state = self.refresh()
        if not self._has_ticket(state):
            self._record("no_tickets", tickets=state.tickets)
            raise TeamClashStop(
                "team_clash_no_tickets",
                "Team Clash ticket is no longer available",
            )
        self.active_mission = mission
        self._record(
            "prepared",
            mission_id=mission.mission_id,
            def_id=mission.def_id,
            deck_group_id=group.def_id,
            deck_id=slot.deck_id,
            reward=mission.reward,
        )
        return mission
