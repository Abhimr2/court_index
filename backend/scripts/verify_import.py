from sqlalchemy import select, func, text

from backend.app.database import SessionLocal
from backend.app.models.player import Player
from backend.app.models.player_rating import PlayerRating


def main():

    with SessionLocal() as db:

        player_count = db.scalar(
            select(func.count()).select_from(Player)
        )

        rating_count = db.scalar(
            select(func.count()).select_from(PlayerRating)
        )

        snapshot_count = db.scalar(
            select(
                func.count(
                    func.distinct(PlayerRating.rating_date)
                )
            )
        )

        latest_date = db.scalar(
            select(func.max(PlayerRating.rating_date))
        )

        latest_count = db.scalar(
            select(func.count())
            .select_from(PlayerRating)
            .where(PlayerRating.rating_date == latest_date)
        )

        print("Database Verification\n")

        print("Total players:", player_count)
        print("Total ratings:", rating_count)
        print("Total snapshots:", snapshot_count)
        print("Latest date:", latest_date)
        print("Latest ratings:", latest_count)

        query = text("""
            SELECT
                p.first_name,
                p.last_name,
                r.overall_rating,
                r.offensive_rating,
                r.defensive_rating,
                ROUND(r.total_rapm::numeric, 2) AS total_rapm
            FROM players p
            INNER JOIN player_ratings r
                ON p.player_id = r.player_id
            WHERE r.rating_date = (
                SELECT MAX(rating_date)
                FROM player_ratings
            )
            AND r.is_provisional = FALSE
            AND r.model_version = 'courtindex-dynamic-v1'
            ORDER BY
                r.overall_rating DESC,
                r.total_rapm DESC,
                p.player_id ASC
            LIMIT 10
        """)

        results = db.execute(query).mappings().all()

        print("\nTop 10 Eligible Players\n")

        for rank, row in enumerate(results, start=1):

            print(
                f"{rank}. "
                f"{row['first_name']} "
                f"{row['last_name']} | "
                f"OVR: {row['overall_rating']} | "
                f"OFF: {row['offensive_rating']} | "
                f"DEF: {row['defensive_rating']} | "
                f"RAPM: {row['total_rapm']}"
            )


if __name__ == "__main__":
    main()