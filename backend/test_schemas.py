from datetime import date

from pydantic import ValidationError
from sqlalchemy import select

from backend.app.database import SessionLocal
from backend.app.models.player import Player
from backend.app.models.player_rating import PlayerRating

from backend.app.schemas.player import (
    PlayerResponse,
    PlayerDetailResponse,
    PlayerListResponse
)

from backend.app.schemas.player_rating import (
    PlayerRatingResponse,
    RatingHistoryResponse
)

from backend.app.schemas.team import TeamResponse

from backend.app.schemas.leaderboard import (
    LeaderboardEntry,
    LeaderboardResponse
)


def main():

    with SessionLocal() as db:

        rating = db.scalar(
            select(PlayerRating)
            .where(PlayerRating.is_provisional.is_(False))
            .order_by(
                PlayerRating.rating_date.desc(),
                PlayerRating.total_rapm.desc()
            )
            .limit(1)
        )

        assert rating is not None

        player = db.get(Player, rating.player_id)

        assert player is not None

        # Test ORM conversion
        player_response = PlayerResponse.model_validate(
            player
        )

        rating_response = PlayerRatingResponse.model_validate(
            rating
        )

        print("ORM conversion successful!")

        # Test nested schemas
        detail = PlayerDetailResponse(
            **player_response.model_dump(),
            latest_rating=rating_response,
            current_team=None
        )

        print("\nPlayer Detail:")
        print(detail.model_dump_json(indent=4))

        assert detail.latest_rating is not None
        assert detail.player_id == rating_response.player_id

        # Test rating history
        history = RatingHistoryResponse(
            player_id=player.player_id,
            ratings=[rating_response]
        )

        assert len(history.ratings) == 1

        print("\nRating history successful!")

        # Test pagination
        player_list = PlayerListResponse(
            players=[player_response],
            total=1,
            page=1,
            page_size=20,
            total_pages=1
        )

        assert len(player_list.players) == 1

        print("Pagination successful!")

        # Test team schema
        team = TeamResponse(
            team_id=1,
            team_name="Cleveland Cavaliers",
            abbreviation="CLE",
            city="Cleveland"
        )

        assert team.abbreviation == "CLE"

        print("Team schema successful!")

        # Test leaderboard
        entry = LeaderboardEntry(
            rank=1,
            player_id=player.player_id,
            player_name=(
                f"{player.first_name} "
                f"{player.last_name}"
            ),
            team_abbreviation=None,
            overall_rating=rating.overall_rating,
            offensive_rating=rating.offensive_rating,
            defensive_rating=rating.defensive_rating,
            total_rapm=rating.total_rapm,
            games_played=rating.games_played,
            is_provisional=rating.is_provisional
        )

        leaderboard = LeaderboardResponse(
            rating_date=rating.rating_date,
            season=rating.season,
            entries=[entry],
            total=1,
            page=1,
            page_size=20,
            total_pages=1
        )

        assert leaderboard.entries[0].rank == 1

        print("Leaderboard successful!")

        # Test invalid inputs
        invalid_cases = [
            ("overall_rating", 105),
            ("overall_rating", 39),
            ("offensive_rating", 100),
            ("games_played", -1),
            ("minutes_played", -5.0),
            ("total_std", -1.0),
            ("total_rapm", float("nan"))
        ]

        for field, value in invalid_cases:

            invalid_data = rating_response.model_dump()

            invalid_data[field] = value

            try:
                PlayerRatingResponse.model_validate(
                    invalid_data
                )

            except ValidationError:
                print(f"Rejected invalid {field}: {value}")

            else:
                raise AssertionError(
                    f"Failed to reject invalid {field}"
                )

        print("\nAll schema assertions passed!")


if __name__ == "__main__":
    main()