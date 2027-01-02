from datetime import date

from pydantic import BaseModel, ConfigDict, Field


class PlayerRatingResponse(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    player_id: int = Field(gt=0)

    rating_date: date 
    
    season: str = Field(
        min_length=7,
        max_length=7
    )

    offensive_rapm: float = Field(allow_inf_nan=False)
    defensive_rapm: float = Field(allow_inf_nan=False)
    total_rapm: float = Field(allow_inf_nan=False)

    offensive_rating: int = Field(
        ge=40,
        le=99
    )
    defensive_rating: int = Field(
        ge=40,
        le=99
    )
    overall_rating: int = Field(
        ge=40,
        le=99
    )

    total_std: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    rating_lower_bound: int = Field(
        ge=40,
        le=99
    )
    rating_upper_bound: int = Field(
        ge=40,
        le=99
    )

    games_played: int = Field(ge=0)

    minutes_played: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    is_provisional: bool 

    model_version: str = Field(
        min_length=1,
        max_length=50
    )

class RatingHistoryResponse(BaseModel):

    player_id: int = Field(gt=0)

    ratings: list[PlayerRatingResponse] 