from sqlalchemy.orm import configure_mappers

from backend.app.database import Base

from backend.app.models import (
    Player,
    Team,
    PlayerRating,
    TeamMembership
)


def test_model_registration():

    configure_mappers()

    expected_tables = {
        "players",
        "teams",
        "player_ratings",
        "team_memberships"
    }

    registered_tables = set(Base.metadata.tables.keys())

    print("Registered tables:")

    for table_name in sorted(registered_tables):
        print(table_name)

    assert registered_tables == expected_tables

    print("\nAll models registered successfully!")


def test_player_creation():

    player = Player(
        player_id=101,
        first_name="Donovan",
        last_name="Mitchell"
    )

    assert player.player_id == 101
    assert player.first_name == "Donovan"
    assert player.last_name == "Mitchell"

    print("Player creation successful!")


def test_relationships():

    player = Player(
        player_id=101,
        first_name="Donovan",
        last_name="Mitchell"
    )

    team = Team(
        team_id=1,
        team_name="Cleveland Cavaliers",
        abbreviation="CLE",
        city="Cleveland"
    )

    membership = TeamMembership(
        player=player,
        team=team
    )

    rating = PlayerRating(
        player=player,
        overall_rating=92
    )

    assert membership.player is player
    assert membership.team is team

    assert membership in player.memberships
    assert membership in team.memberships

    assert rating.player is player
    assert rating in player.ratings

    print("Relationship tests successful!")


if __name__ == "__main__":

    test_model_registration()
    test_player_creation()
    test_relationships()

    print("\nAll model assertions passed!")