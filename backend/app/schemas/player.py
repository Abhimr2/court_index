from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from backend.app.schemas.player_rating import PlayerRatingResponse
from backend.app.schemas.team import TeamResponse


class PlayerResponse(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    player_id: int = Field(gt=0)

    first_name: str = Field(
        min_length=1,
        max_length=100
    )

    last_name: str = Field(max_length=100)

    birth_date: date | None = None

    is_active: bool


class PlayerDetailResponse(PlayerResponse):

    current_team: TeamResponse | None = None

    latest_rating: PlayerRatingResponse | None = None


class PlayerListResponse(BaseModel):

    players: list[PlayerResponse]

    total: int = Field(ge=0)

    page: int = Field(ge=1)

    page_size: int = Field(ge=1, le=100)

    total_pages: int = Field(ge=0)