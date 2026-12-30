import numpy as np
import pandas as pd

def initialize_state(
    player_index,
    posterior,
    covariance,
    date
):
    n = len(player_index)

    if posterior.shape != (2 * n,):
        raise ValueError("Invalid posterior shape")

    if covariance.shape != (2 * n, 2 * n):
        raise ValueError("Invalid covariance shape")

    state = {
        "mean": posterior.copy(),
        "covariance": covariance.copy(),
        "player_index": player_index.copy(),
        "date": pd.Timestamp(date)
    }

    return state

if __name__ == "__main__":

    player_index = {
        101: 0,
        102: 1
    }

    posterior = np.array([
        6.0, 3.0,
        1.0, 2.0
    ])

    covariance = np.array([
        [0.25, 0.0, 0.1, 0.0],
        [0.0, 1.0, 0.0, 0.2],
        [0.1, 0.0, 0.36, 0.0],
        [0.0, 0.2, 0.0, 0.64]
    ])

    state = initialize_state(
        player_index,
        posterior,
        covariance,
        date="2024-10-22"
    )

    print("State mean:", state["mean"])
    print("Covariance:")
    print(state["covariance"])
    print("Player index:", state["player_index"])
    print("Date:", state["date"])