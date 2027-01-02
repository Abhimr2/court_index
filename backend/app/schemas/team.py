from pydantic import BaseModel, ConfigDict, Field


class TeamResponse(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    team_id: int = Field(gt=0)

    team_name: str = Field(
        min_length=1,
        max_length=100
    )

    abbreviation: str = Field(
        min_length=3,
        max_length=3
    )

    city: str = Field(
        min_length=1,
        max_length=100
    )