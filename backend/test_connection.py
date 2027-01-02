from sqlalchemy import text

from backend.app.database import engine


def test_database_connection():

    with engine.connect() as connection:

        result = connection.execute(
            text("SELECT current_database()")
        )

        database_name = result.scalar_one()

        print("Connected to:", database_name)

        assert database_name == "court_index"

        print("Database connection successful!")


if __name__ == "__main__":
    test_database_connection()