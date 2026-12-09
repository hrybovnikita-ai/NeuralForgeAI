import numpy as np
import pandas as pd


def generate_dataset(samples=10000):
    rng = np.random.default_rng(42)

    labels = rng.choice(
        [0, 1],
        size=samples,
        p=[0.8, 0.2]
    )

    data = pd.DataFrame({
        "packet_size": rng.normal(
            500 + labels * 300, 150, samples
        ).clip(64, 1500),

        "connection_duration": rng.exponential(
            10 + labels * 20
        ),

        "requests_per_second": rng.poisson(
            20 + labels * 40
        ),

        "failed_logins": rng.poisson(
            1 + labels * 5
        ),

        "bytes_sent": rng.lognormal(
            8 + labels, 1
        ),

        "bytes_received": rng.lognormal(
            8 + labels, 1
        ),

        "target": labels
    })

    return data
