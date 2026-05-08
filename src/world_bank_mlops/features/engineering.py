"""Derived feature creation for modeling and DiD-style analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd

from world_bank_mlops.config.settings import Settings


def add_derived_features(df: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Create policy and modeling features on top of the cleaned panel."""

    engineered = df.copy()
    engineered["treatment"] = engineered["country"].isin(settings.treatment_countries).astype(int)
    engineered["post_treatment"] = (engineered["year"] >= settings.policy_year).astype(int)
    engineered["did_term"] = engineered["treatment"] * engineered["post_treatment"]
    engineered["log_population_total"] = np.log1p(engineered["population_total"])
    return engineered
