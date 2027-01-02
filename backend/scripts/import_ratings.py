from pathlib import Path

from backend.app.database import SessionLocal
from backend.app.services.ingestion import import_ratings


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RATINGS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "ratings"
    / "real"
    / "2de144cb08ba"
    / "ratings.parquet"
)


def main():

    print("Starting Court Index database import...\n")

    with SessionLocal() as db:

        try:

            summary = import_ratings(
                db,
                RATINGS_PATH
            )

            db.commit()

            print("\nDatabase import successful!\n")

            for key, value in summary.items():
                print(f"{key}: {value}")

        except Exception:

            db.rollback()

            print("\nImport failed. Transaction rolled back.")

            raise


if __name__ == "__main__":
    main()