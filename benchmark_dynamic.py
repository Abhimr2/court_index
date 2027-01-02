import argparse
import json
import os
from statistics import median
from time import perf_counter
import tracemalloc


if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
from scipy import sparse
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from dynamic_model import initialize_state, kalman_update


def dense_reference(state, H, y, noise_variance, weights):
    H = H.toarray()
    mean, covariance = state["mean"], state["covariance"]
    R = np.diag(noise_variance / weights)
    innovation = y - (H @ mean + state["intercept"])
    S = H @ covariance @ H.T + R
    K = solve(S, H @ covariance, assume_a="pos").T
    A = np.eye(len(mean)) - K @ H
    result = A @ covariance @ A.T + K @ R @ K.T
    return mean + K @ innovation, (result + result.T) / 2


def example(players, rows):
    rng = np.random.default_rng(42)
    slots = np.array([rng.choice(players, 10, replace=False) for _ in range(rows)])
    slots[:, 5:] += players
    signs = np.tile([1.] * 5 + [-1.] * 5, rows)
    H = sparse.csr_matrix((signs, slots.ravel(), np.arange(0, 10 * rows + 1, 10)),
                          shape=(rows, 2 * players))
    factor = rng.normal(size=(2 * players, 12)) / 10
    state = initialize_state(
        {i + 1: i for i in range(players)}, rng.normal(size=2 * players),
        np.eye(2 * players) + factor @ factor.T, "2024-11-12", intercept=110.,
    )
    return state, H, 100. * rng.binomial(3, .37, size=rows), 7400., rng.integers(1, 4, rows)


def measure(operation, repeats):
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        operation()
        elapsed.append(perf_counter() - start)
    tracemalloc.start()
    result = operation()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, {"median_seconds": median(elapsed), "peak_traced_MiB": peak / 2**20}


def main():
    parser = argparse.ArgumentParser(description="Compare one exact weighted Kalman update with dense Joseph.")
    parser.add_argument("--players", type=int, default=100)
    parser.add_argument("--rows", type=int, default=1200)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--block-size", type=int, default=64)
    args = parser.parse_args()
    if args.players < 10 or min(args.repeats, args.rows, args.block_size) < 1:
        parser.error("Use at least ten players and positive row, block and repeat counts.")

    with threadpool_limits(limits=1, user_api="blas"):
        state, H, y, noise, weights = example(args.players, args.rows)

        def optimized():
            result = kalman_update(state, H, y, noise, weights=weights, block_size=args.block_size)
            return result["mean"], result["covariance"]

        reference, dense_stats = measure(lambda: dense_reference(state, H, y, noise, weights), args.repeats)
        actual, block_stats = measure(optimized, args.repeats)
        for left, right in zip(reference, actual, strict=True):
            np.testing.assert_allclose(left, right, rtol=1e-10, atol=1e-10)
    print(json.dumps({
        **vars(args), "seed": 42, "blas_threads_requested": 1,
        "dense": dense_stats, "bounded": block_stats,
        "speedup": dense_stats["median_seconds"] / block_stats["median_seconds"],
        "peak_traced_ratio": dense_stats["peak_traced_MiB"] / block_stats["peak_traced_MiB"],
        "max_mean_error": float(np.max(np.abs(reference[0] - actual[0]))),
        "max_covariance_error": float(np.max(np.abs(reference[1] - actual[1]))),
    }, indent=2))


if __name__ == "__main__":
    main()
