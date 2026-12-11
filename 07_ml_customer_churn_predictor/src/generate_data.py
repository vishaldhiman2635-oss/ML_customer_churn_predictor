from pathlib import Path
import numpy as np
import pandas as pd


def generate_churn_dataset(n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, size=n_samples)
    monthly_charges = np.round(rng.uniform(20.0, 118.0, size=n_samples), 2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n_samples, p=[0.55, 0.25, 0.20])
    internet_service = rng.choice(["Fiber optic", "DSL", "No"], size=n_samples, p=[0.45, 0.35, 0.20])
    support_tickets = rng.poisson(1.4, size=n_samples)
    paperless_billing = rng.choice(["Yes", "No"], size=n_samples, p=[0.6, 0.4])

    logit = (
        -0.8
        + 1.35 * (contract == "Month-to-month")
        - 0.95 * (contract == "Two year")
        + 0.75 * (internet_service == "Fiber optic")
        + 0.022 * (monthly_charges - 60.0)
        - 0.032 * tenure
        + 0.28 * support_tickets
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(n_samples) < prob).astype(int)

    return pd.DataFrame({
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": np.round(tenure * monthly_charges, 2),
        "contract": contract,
        "internet_service": internet_service,
        "support_tickets": support_tickets,
        "paperless_billing": paperless_billing,
        "churn": churn,
    })


if __name__ == "__main__":
    out = Path("data/telco_churn.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_churn_dataset()
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out} (churn rate: {df['churn'].mean():.2%})")
