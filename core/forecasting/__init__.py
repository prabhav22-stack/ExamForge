from core.forecasting.beta_binomial import fit_beta_binomial_binary
from core.forecasting.concept_miner import mine_unit_repeat_clusters
from core.forecasting.dirichlet_multinomial import (
    fit_dirichlet_multinomial,
    forecast_orthogonal_bihar_footprint,
)
from core.forecasting.gamma_poisson import fit_gamma_poisson_units, unit_predictive_pmf
from core.forecasting.regime_and_trends import (
    compute_fdr_trends,
    compute_unit_substitution_pairs,
    permutation_regime_shift_test,
)


def __getattr__(name: str):
    if name == "run_master_forecast":
        from core.forecasting.master_forecaster import run_master_forecast
        return run_master_forecast
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "fit_beta_binomial_binary",
    "mine_unit_repeat_clusters",
    "fit_dirichlet_multinomial",
    "forecast_orthogonal_bihar_footprint",
    "fit_gamma_poisson_units",
    "unit_predictive_pmf",
    "run_master_forecast",
    "compute_fdr_trends",
    "compute_unit_substitution_pairs",
    "permutation_regime_shift_test",
]
