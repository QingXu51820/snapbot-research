"""Human-readable rendering of a reconstructed episode."""

from __future__ import annotations

from snapbot.types import Episode


def render_episode(episode: Episode) -> str:
    lines: list[str] = []
    lines.append(f"match {episode.match_id}  winner={episode.winner}  cubes={episode.cubes}")
    meta = episode.reconstruction
    if meta:
        lines.append(
            f"  local_index={meta.get('local_index')} turns={meta.get('turns_taken')} "
            f"local_cards={meta.get('local_cards_played')} opponent_cards={meta.get('opponent_cards_played')}"
        )
        if meta.get("unknown_fields"):
            lines.append(f"  unknown fields: {', '.join(meta['unknown_fields'])}")
    for turn in sorted({t.turn for t in episode.transitions}):
        lines.append(f"turn {turn}")
        for transition in [t for t in episode.transitions if t.turn == turn]:
            side = "me " if transition.player == 0 else "opp"
            action = transition.action
            if action.type.value == "play":
                lines.append(f"  {side} play {action.card_def_id} -> lane {action.location}")
            else:
                lines.append(f"  {side} {action.type.value}")
    final = episode.states[-1] if episode.states else None
    if final is not None:
        for owner in (0, 1):
            lanes = final.board.get(owner, [])
            rendered = [
                ", ".join(f"{c.card_def_id}({c.power})" for c in lane) or "-" for lane in lanes
            ]
            label = "me " if owner == 0 else "opp"
            lines.append(f"board {label}: " + " | ".join(rendered))
        lines.append(f"locations: {', '.join(final.locations)}")
    return "\n".join(lines)
