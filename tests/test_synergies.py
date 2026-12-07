from snapbot.knowledge.abilities import AbilityIndex
from snapbot.knowledge.synergies import SynergyIndex


def test_destroy_source_links_to_destroy_payoff():
    abilities = AbilityIndex.from_records(
        [
            {
                "defId": "Carnage",
                "name": "Carnage",
                "description": "On Reveal: Destroy your other cards here.",
                "cost": 2,
                "power": 2,
                "series": 3,
            },
            {
                "defId": "Knull",
                "name": "Knull",
                "description": "Ongoing: Has the combined Power of all cards destroyed this game.",
                "cost": 6,
                "power": 0,
                "series": 5,
            },
        ]
    )
    edges = SynergyIndex.from_abilities(abilities).edges_for(["Carnage"], limit=10)
    assert any(
        edge.source_def_id == "Carnage" and edge.target_def_id == "Knull"
        for edge in edges
    )
