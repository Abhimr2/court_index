from __future__ import annotations

from datetime import date

from sqlalchemy import BigInteger, Boolean, Date, String, true
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database import Base


class Player(Base):

    __tablename__ = "players"

    player_id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=False
    )

    first_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    last_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    birth_date: Mapped[date | None] = mapped_column(
        Date,
        nullable=True
    )

    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default=true()
    )

    ratings: Mapped[list["PlayerRating"]] = relationship(
        back_populates="player"
    )

    memberships: Mapped[list["TeamMembership"]] = relationship(
        back_populates="player"
    )