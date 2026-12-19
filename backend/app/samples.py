from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

from .schemas import SampleDatasetInfo


SAMPLE_CATALOG: list[SampleDatasetInfo] = [
    SampleDatasetInfo(
        id="housing_prices",
        name="Housing Prices",
        filename="housing_prices.csv",
        task_label="Regression",
        description="600 residential listings with square footage, neighborhood, age, and sale prices.",
        default_target="sale_price",
    ),
    SampleDatasetInfo(
        id="customer_churn",
        name="Customer Churn",
        filename="customer_churn.csv",
        task_label="Classification",
        description="700 SaaS subscriber accounts with usage metrics, billing plan, and imbalanced churn labels.",
        default_target="churned",
    ),
    SampleDatasetInfo(
        id="customer_segments",
        name="Customer Segments",
        filename="customer_segments.csv",
        task_label="Clustering",
        description="480 retail shoppers across spend, visit frequency, basket size, and channel behavior.",
        default_target=None,
    ),
]


def _generate_housing_prices() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 600

    listing_id = [f"MLS-{100000 + i}" for i in range(n)]
    country = ["USA"] * n  # Constant column to demonstrate auto-drop warning

    sqft = rng.normal(1950, 520, n).clip(650, 4600).round(0)
    bedrooms = np.clip(np.round(sqft / 620 + rng.normal(0, 0.55, n)), 1, 6).astype(int)
    bathrooms = np.clip(np.round((bedrooms * 0.75 + rng.normal(0, 0.4, n)) * 2) / 2, 1.0, 4.5)
    lot_sqft = (sqft * rng.uniform(1.8, 4.2, n) + rng.normal(0, 400, n)).clip(1200, 18000).round(0)
    year_built = rng.integers(1955, 2024, n)
    garage_cars = rng.choice([0, 1, 2, 3], size=n, p=[0.1, 0.25, 0.5, 0.15])
    neighborhood = rng.choice(
        ["Oakridge", "Midtown", "Harborview", "Westside", "Greenfield"],
        size=n,
        p=[0.24, 0.22, 0.18, 0.20, 0.16],
    )
    condition = rng.choice(["Fair", "Good", "Excellent"], size=n, p=[0.18, 0.57, 0.25])
    has_pool = rng.choice([0, 1], size=n, p=[0.82, 0.18])

    neighborhood_premium = {
        "Oakridge": 68000,
        "Midtown": 52000,
        "Harborview": 95000,
        "Westside": 28000,
        "Greenfield": 15000,
    }
    condition_premium = {"Fair": -22000, "Good": 0, "Excellent": 38000}

    price = (
        95000
        + sqft * 185
        + bedrooms * 11500
        + bathrooms * 16000
        + lot_sqft * 4.5
        + (year_built - 1955) * 950
        + garage_cars * 14000
        + has_pool * 24000
        + np.array([neighborhood_premium[x] for x in neighborhood])
        + np.array([condition_premium[x] for x in condition])
        + rng.normal(0, 26000, n)
    ).clip(110000, 1600000).round(-2)

    df = pd.DataFrame(
        {
            "listing_id": listing_id,
            "country": country,
            "sqft": sqft.astype(float),
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "lot_sqft": lot_sqft.astype(float),
            "year_built": year_built,
            "garage_cars": garage_cars,
            "neighborhood": neighborhood,
            "condition": condition,
            "has_pool": has_pool,
            "sale_price": price,
        }
    )

    # Inject realistic missingness (including a mild outlier)
    miss_lot = rng.choice(n, size=36, replace=False)
    df.loc[miss_lot, "lot_sqft"] = np.nan
    miss_nb = rng.choice(n, size=18, replace=False)
    df.loc[miss_nb, "neighborhood"] = np.nan
    df.loc[5, "lot_sqft"] = 48000.0  # outlier for clipping demonstration

    return df


def _generate_customer_churn() -> pd.DataFrame:
    rng = np.random.default_rng(108)
    n = 700

    customer_id = [f"CUST-{20000 + i}" for i in range(n)]
    tenure_months = rng.integers(1, 60, n)
    monthly_spend = rng.normal(78, 34, n).clip(15, 280).round(2)
    support_tickets = rng.poisson(1.6, n)
    weekly_logins = rng.gamma(2.5, 2.2, n).clip(0, 35).round(1)
    plan_tier = rng.choice(["Starter", "Pro", "Business"], size=n, p=[0.48, 0.37, 0.15])
    billing_cycle = rng.choice(["Monthly", "Annual"], size=n, p=[0.66, 0.34])
    autopay_enabled = rng.choice(["Yes", "No"], size=n, p=[0.74, 0.26])

    # Build realistic imbalanced churn (~12-13% positive)
    logits = (
        -2.6
        - 0.045 * tenure_months
        + 0.012 * monthly_spend
        + 0.58 * support_tickets
        - 0.24 * weekly_logins
        + np.where(billing_cycle == "Monthly", 0.95, -0.75)
        + np.where(autopay_enabled == "No", 0.65, -0.25)
        + np.where(plan_tier == "Starter", 0.35, -0.2)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    churned = (rng.uniform(0, 1, n) < probs).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure_months": tenure_months,
            "monthly_spend": monthly_spend,
            "support_tickets": support_tickets,
            "weekly_logins": weekly_logins,
            "plan_tier": plan_tier,
            "billing_cycle": billing_cycle,
            "autopay_enabled": autopay_enabled,
            "churned": np.where(churned == 1, "Yes", "No"),
        }
    )

    miss_logins = rng.choice(n, size=28, replace=False)
    df.loc[miss_logins, "weekly_logins"] = np.nan
    miss_tier = rng.choice(n, size=14, replace=False)
    df.loc[miss_tier, "plan_tier"] = np.nan

    return df


def _generate_customer_segments() -> pd.DataFrame:
    rng = np.random.default_rng(2025)
    n = 480

    centers = np.array(
        [
            [1800, 18, 95, 34],   # Loyal high spenders
            [420, 6, 48, 12],     # Casual low spenders
            [1150, 26, 42, 24],   # Frequent small-basket shoppers
            [2400, 7, 290, 20],   # Big-ticket infrequent buyers
        ]
    )
    cluster_std = np.array([220, 3.2, 22, 6.5])
    X, labels = make_blobs(
        n_samples=n,
        centers=centers,
        cluster_std=cluster_std,
        random_state=2025,
    )

    member_id = [f"MEM-{5000 + i}" for i in range(n)]
    annual_spend = np.clip(X[:, 0], 80, 4200).round(2)
    visit_frequency = np.clip(X[:, 1], 1, 45).round(1)
    avg_basket_size = np.clip(X[:, 2], 12, 480).round(2)
    tenure_months = np.clip(X[:, 3], 1, 60).round(0).astype(int)

    channel_map = {
        0: ["App", "Web", "In-Store"],
        1: ["Web", "In-Store", "App"],
        2: ["App", "In-Store", "Web"],
        3: ["In-Store", "Web", "App"],
    }
    preferred_channel = [
        rng.choice(channel_map[int(lbl)], p=[0.6, 0.25, 0.15]) for lbl in labels
    ]

    df = pd.DataFrame(
        {
            "member_id": member_id,
            "annual_spend": annual_spend,
            "visit_frequency": visit_frequency,
            "avg_basket_size": avg_basket_size,
            "tenure_months": tenure_months,
            "preferred_channel": preferred_channel,
        }
    )

    miss_basket = rng.choice(n, size=18, replace=False)
    df.loc[miss_basket, "avg_basket_size"] = np.nan

    return df


def build_sample_dataset(sample_id: str) -> tuple[SampleDatasetInfo, pd.DataFrame]:
    info: Optional[SampleDatasetInfo] = next(
        (item for item in SAMPLE_CATALOG if item.id == sample_id), None
    )
    if info is None:
        raise KeyError(f"Unknown sample dataset: {sample_id}")

    if sample_id == "housing_prices":
        df = _generate_housing_prices()
    elif sample_id == "customer_churn":
        df = _generate_customer_churn()
    elif sample_id == "customer_segments":
        df = _generate_customer_segments()
    else:
        raise KeyError(f"Unknown sample dataset: {sample_id}")

    return info, df
