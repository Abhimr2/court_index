from datetime import date

from pydantic import BaseModel, ConfigDict, Field


class LeaderboardEntry(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    rank: int = Field(ge=1)

    player_id: int = Field(gt=0)

    player_name: str = Field(min_length=1)

    team_abbreviation: str | None = Field(
        default=None,
        min_length=3,
        max_length=3
    )

    overall_rating: int = Field(ge=40, le=99)

    offensive_rating: int = Field(ge=40, le=99)

    defensive_rating: int = Field(ge=40, le=99)

    total_rapm: float = Field(allow_inf_nan=False)

    games_played: int = Field(ge=0)

    is_provisional: bool


class LeaderboardResponse(BaseModel):

    rating_date: date

    season: str = Field(
        min_length=7,
        max_length=7
    )

    entries: list[LeaderboardEntry]

    total: int = Field(ge=0)

    page: int = Field(ge=1)

    page_size: int = Field(ge=1, le=100)

    total_pages: int = Field(ge=0)