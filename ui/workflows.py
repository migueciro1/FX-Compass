"""Orquestación entre los motores P, Q y cobertura para la interfaz local.

Este módulo no depende de Streamlit; permite probar la integración de forma
independiente y conserva los contratos financieros de trm_core.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isclose
from typing import Any
import numpy as np

from trm_core.simulation import SimulationConfig, SimulationResult, simulate
from trm_core.options import (
    OptionConfig, OptionSimulationResult, OptionValuation,
    RateConvention, OptionType, simulate_risk_neutral, value_options,
)
from trm_core.hedging import (
    CoverageConfig, CoverageResult, OperationType, PremiumMethod,
    PremiumQuote, compare_coverage_ratios, evaluate_coverage, make_manual_quote,
)


@dataclass(frozen=True)
class CoverageBundle:
    buyer: CoverageResult
    seller: CoverageResult
    buyer_ratio_results: tuple[CoverageResult, ...]
    seller_ratio_results: tuple[CoverageResult, ...]


def run_historical_simulation(*, spot: float, mu: float, sigma: float,
                              horizon_days: int, n_scenarios: int,
                              seed: int | None) -> SimulationResult:
    config = SimulationConfig(
        spot=float(spot), mu=float(mu), sigma=float(sigma),
        horizon_days=int(horizon_days), n_scenarios=int(n_scenarios),
        seed=None if seed is None else int(seed),
    )
    return simulate(config)


def run_option_valuation(*, spot: float, strike: float, sigma: float,
                         rd_input: float, rf_input: float,
                         rd_convention: str, rf_convention: str,
                         horizon_days: int, n_scenarios: int,
                         seed: int | None, option_type: str = "call") -> tuple[OptionSimulationResult, OptionValuation]:
    config = OptionConfig(
        spot=float(spot), strike=float(strike), sigma=float(sigma),
        rd_input=float(rd_input), rf_input=float(rf_input),
        horizon_days=int(horizon_days), n_scenarios=int(n_scenarios),
        seed=None if seed is None else int(seed),
        rd_convention=RateConvention(rd_convention),
        rf_convention=RateConvention(rf_convention),
        option_type=OptionType(option_type),
    )
    result = simulate_risk_neutral(config)
    return result, value_options(result)


def option_quote_compatibility(
    source: SimulationResult,
    option_result: OptionSimulationResult | None,
    *, strike: float,
) -> tuple[bool, str]:
    """Comprueba spot, strike, volatilidad y vencimiento antes de reutilizar prima Q."""
    if option_result is None:
        return False, "Ejecute primero el módulo 2 o seleccione primas manuales."
    p = source.config
    q = option_result.config
    checks = [
        (isclose(p.spot, q.spot, rel_tol=0.0, abs_tol=1e-8), "El spot de la valoración Q no coincide con el spot de la simulación P."),
        (isclose(float(strike), q.strike, rel_tol=0.0, abs_tol=1e-8), "El strike de la cobertura no coincide con el strike de la valoración Q."),
        (isclose(p.sigma, q.sigma, rel_tol=0.0, abs_tol=1e-10), "La volatilidad de la valoración Q no coincide con la volatilidad vigente de P."),
        (p.horizon_days == q.horizon_days, "El vencimiento de la valoración Q no coincide con el horizonte de P."),
    ]
    for ok, message in checks:
        if not ok:
            return False, message
    return True, "Prima Q compatible: spot, strike, volatilidad y vencimiento coinciden."


def _quote_from_valuation(valuation: OptionValuation, operation: OperationType,
                          method: PremiumMethod) -> PremiumQuote:
    option_type = OptionType.CALL if operation is OperationType.BUYER else OptionType.PUT
    metric = valuation.call if option_type is OptionType.CALL else valuation.put
    premium = metric.mc_price if method is PremiumMethod.MONTE_CARLO else metric.bsm_price
    c = valuation.config
    return PremiumQuote(
        option_type=option_type,
        premium_per_usd=float(premium),
        method=method,
        source=f"Módulo 2 · {method.value}",
        spot=c.spot,
        strike=c.strike,
        horizon_days=c.horizon_days,
        rd_continuous=c.rd_continuous,
        pricing_run_id=valuation.metadata.run_id,
        measure="Q",
    )


def run_coverage_bundle(
    source: SimulationResult,
    *,
    option_result: OptionSimulationResult | None,
    valuation: OptionValuation | None,
    notional_usd: float,
    strike: float,
    coverage_ratio: float,
    premium_mode: str,
    premium_call_manual: float = 0.0,
    premium_put_manual: float = 0.0,
    manual_rd_continuous: float = 0.0,
    capitalize_premium: bool = True,
    ratios=(0.0, 0.25, 0.50, 0.75, 1.0),
) -> CoverageBundle:
    """Calcula importador y exportador con el mismo vector terminal P."""
    if premium_mode == "Manual":
        buyer_quote = make_manual_quote(OperationType.BUYER, premium_call_manual,
                                        manual_rd_continuous, "Prima Call ingresada manualmente")
        seller_quote = make_manual_quote(OperationType.SELLER, premium_put_manual,
                                         manual_rd_continuous, "Prima Put ingresada manualmente")
    else:
        if option_result is None or valuation is None:
            raise ValueError("No hay valoración Q disponible; ejecute el módulo 2 o utilice primas manuales.")
        if valuation.metadata != option_result.metadata or valuation.config != option_result.config:
            raise ValueError("La valoración y la simulación Q pertenecen a ejecuciones distintas.")
        if premium_mode not in {"Garman-Kohlhagen", "Monte Carlo"}:
            raise ValueError("Método de prima desconocido.")
        compatible, message = option_quote_compatibility(source, option_result, strike=strike)
        if not compatible:
            raise ValueError(message)
        method = PremiumMethod.GARMAN_KOHLHAGEN if premium_mode == "Garman-Kohlhagen" else PremiumMethod.MONTE_CARLO
        buyer_quote = _quote_from_valuation(valuation, OperationType.BUYER, method)
        seller_quote = _quote_from_valuation(valuation, OperationType.SELLER, method)

    buyer_config = CoverageConfig(
        operation=OperationType.BUYER, notional_usd=notional_usd,
        strike=strike, coverage_ratio=coverage_ratio,
        premium_quote=buyer_quote, capitalize_premium=capitalize_premium,
        horizon_days=source.config.horizon_days,
    )
    seller_config = CoverageConfig(
        operation=OperationType.SELLER, notional_usd=notional_usd,
        strike=strike, coverage_ratio=coverage_ratio,
        premium_quote=seller_quote, capitalize_premium=capitalize_premium,
        horizon_days=source.config.horizon_days,
    )
    buyer = evaluate_coverage(source, buyer_config)
    seller = evaluate_coverage(source, seller_config)
    buyer_ratios = tuple(compare_coverage_ratios(source, buyer_config, ratios=ratios))
    seller_ratios = tuple(compare_coverage_ratios(source, seller_config, ratios=ratios))
    if buyer.source_run_id != seller.source_run_id or buyer.source_run_id != source.metadata.run_id:
        raise RuntimeError("La cobertura no conservó la identidad de la simulación P.")
    return CoverageBundle(buyer, seller, buyer_ratios, seller_ratios)


def risk_reduction_pct(result):
    """Sin dispersión inicial, la reducción relativa no está definida."""
    a, b = result.result_unhedged_cop, result.result_hedged_cop
    if np.ptp(a) == 0:
        return None
    return float(100 * (1 - np.std(b, ddof=1) / np.std(a, ddof=1)))
