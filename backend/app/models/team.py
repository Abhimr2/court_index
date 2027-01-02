from __future__ import annotations

from sqlalchemy import BigInteger, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database import Base


class Team(Base):

    __tablename__ = "teams"

    # Define team_id
    team_id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=False
    )

    # Define team_name
    team_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    # Define abbreviation
    abbreviation: Mapped[str] = mapped_column(
        String(3),
        nullable=False
    )

    # Define city
    city: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        unique=True
    )

    # Define memberships relationship
    memberships: Mapped[list["TeamMembership"]] = relationship(
        back_populates="team"
    )