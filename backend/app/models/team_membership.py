from __future__ import annotations

from datetime import date

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Date,
    ForeignKey,
    Identity,
    UniqueConstraint
)

from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database import Base


class TeamMembership(Base):

    __tablename__ = "team_memberships"

    # Table constraints
    __table_args__ = (
        CheckConstraint(
            "end_date IS NULL OR end_date > start_date",
            name="ck_membership_dates"
        ),
        UniqueConstraint(
            "player_id",
            "team_id",
            "start_date",
            name="uq_player_team_start_date"
        ),
    )

    # Primary key
    membership_id: Mapped[int] = mapped_column(
        BigInteger,
        Identity(),
        primary_key=True
    )

    # Player foreign key
    player_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("players.player_id"),
        nullable=False
    )

    # Team foreign key
    team_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("teams.team_id"),
        nullable=False
    )

    # Membership start date
    start_date: Mapped[date] = mapped_column(
        Date,
        nullable=False
    )

    # Membership end date
    end_date: Mapped[date | None] = mapped_column(
        Date,
        nullable=True
    )

    # Player relationship
    player: Mapped["Player"] = relationship(
        back_populates="memberships"
    )

    # Team relationship
    team: Mapped["Team"] = relationship(
        back_populates="memberships"
    )