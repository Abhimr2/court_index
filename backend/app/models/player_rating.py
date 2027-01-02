from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Double,
    ForeignKey,
    Identity,
    Integer,
    String,
    UniqueConstraint,
    func
)

from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database import Base


class PlayerRating(Base):

    __tablename__ = "player_ratings"

    # Table constraints
    __table_args__ = (
        CheckConstraint(
            "offensive_rating BETWEEN 40 AND 99",
            name="ck_offensive_rating_range"
        ),
        CheckConstraint(
            "defensive_rating BETWEEN 40 AND 99",
            name="ck_defensive_rating_range"
        ),
        CheckConstraint(
            "overall_rating BETWEEN 40 AND 99",
            name="ck_overall_rating_range"
        ),
        CheckConstraint(
            "rating_lower_bound BETWEEN 40 AND 99",
            name="ck_rating_lower_bound_range"
        ),
        CheckConstraint(
            "rating_upper_bound BETWEEN 40 AND 99",
            name="ck_rating_upper_bound_range"
        ),
        CheckConstraint(
            "rating_lower_bound <= overall_rating "
            "AND overall_rating <= rating_upper_bound",
            name="ck_rating_interval_order"
        ),
        CheckConstraint(
            "total_std >= 0",
            name="ck_total_std_nonnegative"
        ),
        CheckConstraint(
            "games_played >= 0",
            name="ck_games_played_nonnegative"
        ),
        CheckConstraint(
            "minutes_played >= 0",
            name="ck_minutes_played_nonnegative"
        ),
        UniqueConstraint(
            "player_id",
            "rating_date",
            "model_version",
            name="uq_player_rating_date_version"
        ),
    )

    # Primary key
    rating_id: Mapped[int] = mapped_column(
        BigInteger,
        Identity(),
        primary_key=True
    )

    # Foreign key
    player_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("players.player_id"),
        nullable=False
    )

    # Rating date and season
    rating_date: Mapped[date] = mapped_column(
        Date,
        nullable=False
    )

    season: Mapped[str] = mapped_column(
        String(7),
        nullable=False
    )

    # RAPM values
    offensive_rapm: Mapped[float] = mapped_column(
        Double,
        nullable=False
    )

    defensive_rapm: Mapped[float] = mapped_column(
        Double,
        nullable=False
    )

    total_rapm: Mapped[float] = mapped_column(
        Double,
        nullable=False
    )

    # Court Index ratings
    offensive_rating: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    defensive_rating: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    overall_rating: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    # Uncertainty measurements
    total_std: Mapped[float] = mapped_column(
        Double,
        nullable=False
    )

    rating_lower_bound: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    rating_upper_bound: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    # Playing time
    games_played: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    minutes_played: Mapped[float] = mapped_column(
        Double,
        nullable=False
    )

    # Provisional rating status
    is_provisional: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False
    )

    # Model version
    model_version: Mapped[str] = mapped_column(
        String(50),
        nullable=False
    )

    # Automatic creation timestamp
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now()
    )

    # Player relationship
    player: Mapped["Player"] = relationship(
        back_populates="ratings"
    )