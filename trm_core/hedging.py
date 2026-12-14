"""Cobertura cambiaria con escenarios históricos P del módulo 1.

Los resultados se expresan en COP. La prima se expresa en COP por USD
cubierto. Por defecto, la prima pagada al inicio se lleva a valor equivalente
al vencimiento con la tasa doméstica continua de la cotización.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from math import exp, isfinite
from numbers import Real
from pathlib import Path
import json

import numpy as np

from .contracts import DAYS_PER_YEAR, Measure, require_coverage_source
from .options import OptionType


class OperationType(str, Enum):
    BUYER = "buyer"
    SELLER = "seller"


class PremiumMethod(str, Enum):
    MONTE_CARLO = "monte_carlo"
    GARMAN_KOHLHAGEN = "garman_kohlhagen"
    MANUAL = "manual"


def _finite(name: str, value) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} debe ser un número finito.")
    return float(value)


@dataclass(frozen=True)
class PremiumQuote:
    """Cotización de prima por USD de nominal cubierto."""
    option_type: OptionType
    premium_per_usd: float
    method: PremiumMethod
    source: str
    spot: float | None = None
    strike: float | None = None
    horizon_days: int | None = None
    rd_continuous: float = 0.0
    pricing_run_id: str | None = None
    measure: str = "Q"

    def __post_init__(self):
        try:
            object.__setattr__(self, "option_type", OptionType(self.option_type))
            object.__setattr__(self, "method", PremiumMethod(self.method))
        except ValueError as exc:
            raise ValueError("Tipo de opción o método de prima inválido.") from exc
        premium = _finite("prima por USD", self.premium_per_usd)
        rd = _finite("tasa doméstica continua", self.rd_continuous)
        if premium < 0:
            raise ValueError("La prima no puede ser negativa.")
        object.__setattr__(self, "premium_per_usd", premium)
        object.__setattr__(self, "rd_continuous", rd)
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("Se debe identificar el origen de la prima.")
        if self.method is PremiumMethod.MANUAL:
            if self.measure != "MANUAL":
                object.__setattr__(self, "measure", "MANUAL")
        else:
            if self.measure != Measure.RISK_NEUTRAL.value:
                raise ValueError("La prima de opciones debe provenir de una valoración bajo Q.")
            for name in ("spot", "strike"):
                value = _finite(name, getattr(self, name))
                if value <= 0:
                    raise ValueError(f"{name} debe ser positivo.")
                object.__setattr__(self, name, value)
            if type(self.horizon_days) is not int or self.horizon_days <= 0:
                raise ValueError("La cotización debe incluir un vencimiento válido.")
            if not isinstance(self.pricing_run_id, str) or not self.pricing_run_id.strip():
                raise ValueError("La cotización debe incluir el ID de valoración.")


@dataclass(frozen=True)
class CoverageConfig:
    operation: OperationType
    notional_usd: float
    strike: float
    coverage_ratio: float
    premium_quote: PremiumQuote
    capitalize_premium: bool = True
    horizon_days: int | None = None

    def __post_init__(self):
        try:
            object.__setattr__(self, "operation", OperationType(self.operation))
        except ValueError as exc:
            raise ValueError("La operación debe ser buyer o seller.") from exc
        for name in ("notional_usd", "strike", "coverage_ratio"):
            object.__setattr__(self, name, _finite(name, getattr(self, name)))
        if self.notional_usd <= 0:
            raise ValueError("El monto de la operación debe ser mayor que cero.")
        if self.strike <= 0:
            raise ValueError("El strike debe ser positivo.")
        if not 0 <= self.coverage_ratio <= 1:
            raise ValueError("El porcentaje de cobertura debe estar entre 0 y 1.")
        if not isinstance(self.premium_quote, PremiumQuote):
            raise ValueError("Se requiere una cotización de prima validada.")
        if not isinstance(self.capitalize_premium, bool):
            raise ValueError("capitalize_premium debe ser booleano.")
        if self.horizon_days is not None and (type(self.horizon_days) is not int or self.horizon_days <= 0):
            raise ValueError("El horizonte de la operación debe ser un entero positivo.")

    @property
    def required_option(self) -> OptionType:
        return OptionType.CALL if self.operation is OperationType.BUYER else OptionType.PUT


@dataclass(frozen=True, eq=False)
class CoverageResult:
    config: CoverageConfig
    source_run_id: str
    source_seed: int | None
    source_n_scenarios: int
    horizon_days: int
    spot: float
    terminal_trm: np.ndarray
    result_unhedged_cop: np.ndarray
    result_hedged_cop: np.ndarray
    net_benefit_cop: np.ndarray
    effective_rate_unhedged: np.ndarray
    effective_rate_hedged: np.ndarray
    option_payoff_per_usd: np.ndarray
    premium_per_usd_at_maturity: float
    premium_total_at_maturity_cop: float

    def __post_init__(self):
        n = self.source_n_scenarios
        arrays = (
            "terminal_trm", "result_unhedged_cop", "result_hedged_cop",
            "net_benefit_cop", "effective_rate_unhedged",
            "effective_rate_hedged", "option_payoff_per_usd",
        )
        for name in arrays:
            arr = np.asarray(getattr(self, name), dtype=np.float64)
            if arr.shape != (n,) or not np.all(np.isfinite(arr)):
                raise ValueError(f"Vector {name} inválido o incompatible.")
            immutable = np.frombuffer(arr.tobytes(order="C"), dtype=np.float64)
            object.__setattr__(self, name, immutable)
        if self.horizon_days <= 0 or self.spot <= 0:
            raise ValueError("Metadatos de cobertura inválidos.")
        if self.premium_per_usd_at_maturity < 0 or self.premium_total_at_maturity_cop < 0:
            raise ValueError("Prima equivalente inválida.")

    @property
    def label_result(self) -> str:
        return "costo" if self.config.operation is OperationType.BUYER else "ingreso"

    @property
    def benefit_positive_is_good(self) -> bool:
        return True


def load_premium_quote(
    summary_path: str | Path,
    operation: OperationType | str,
    method: PremiumMethod | str = PremiumMethod.GARMAN_KOHLHAGEN,
) -> PremiumQuote:
    """Lee la prima del resumen del módulo 2 y conserva su trazabilidad."""
    operation = OperationType(operation)
    method = PremiumMethod(method)
    if method is PremiumMethod.MANUAL:
        raise ValueError("Para una prima manual use PremiumQuote con method='manual'.")
    data = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    cfg = data.get("config", {})
    metadata = data.get("metadata", {})
    if cfg.get("measure") != Measure.RISK_NEUTRAL.value or metadata.get("measure") != Measure.RISK_NEUTRAL.value:
        raise ValueError("La prima debe proceder de una valoración del módulo 2 bajo Q.")
    option_type = OptionType.CALL if operation is OperationType.BUYER else OptionType.PUT
    metrics = data.get(option_type.value)
    if not isinstance(metrics, dict):
        raise ValueError(f"No existe valoración {option_type.value}.")
    key = "prima_monte_carlo" if method is PremiumMethod.MONTE_CARLO else "prima_garman_kohlhagen"
    premium = metrics.get(key)
    if premium is None:
        raise ValueError(f"El resumen no contiene {key}.")
    return PremiumQuote(
        option_type=option_type,
        premium_per_usd=float(premium),
        method=method,
        source=f"module2_summary:{Path(summary_path).name}",
        spot=float(cfg["spot"]),
        strike=float(cfg["strike"]),
        horizon_days=int(cfg["horizon_days"]),
        rd_continuous=float(cfg["rd_continuous"]),
        pricing_run_id=str(metadata["run_id"]),
        measure=Measure.RISK_NEUTRAL.value,
    )


def _validate_quote_for_coverage(quote: PremiumQuote, source, config: CoverageConfig, operation_days: int):
    if quote.option_type is not config.required_option:
        raise ValueError(
            f"{config.operation.value} requiere opción {config.required_option.value.upper()}."
        )
    if quote.method is PremiumMethod.MANUAL:
        return
    if not np.isclose(quote.spot, source.metadata.spot, rtol=0, atol=1e-8):
        raise ValueError("El spot de la prima no coincide con el spot de los escenarios P.")
    if not np.isclose(quote.strike, config.strike, rtol=0, atol=1e-8):
        raise ValueError("El strike de la cobertura no coincide con el strike de la prima.")
    if quote.horizon_days != operation_days:
        raise ValueError("El vencimiento de la prima no coincide con el horizonte de cobertura.")


def evaluate_coverage(source, config: CoverageConfig) -> CoverageResult:
    """Evalúa la estrategia con el vector terminal exacto de una simulación P."""
    if not hasattr(source, "metadata") or not hasattr(source, "coverage_terminal"):
        raise TypeError("La fuente debe ser SimulationResult del módulo 1.")
    operation_days = config.horizon_days or source.metadata.horizon_days
    source_run_id = require_coverage_source(source.metadata, operation_days)
    terminal = np.asarray(source.coverage_terminal(operation_days), dtype=np.float64)
    _validate_quote_for_coverage(config.premium_quote, source, config, operation_days)

    n = config.notional_usd
    h = config.coverage_ratio
    k = config.strike
    t = operation_days / DAYS_PER_YEAR
    quote = config.premium_quote
    try:
        carry_factor = exp(quote.rd_continuous * t) if config.capitalize_premium else 1.0
    except OverflowError as exc:
        raise ValueError("La capitalización de la prima excede el rango numérico.") from exc
    if not isfinite(carry_factor):
        raise ValueError("Factor de capitalización de prima no finito.")
    premium_maturity = quote.premium_per_usd * carry_factor
    premium_total = premium_maturity * n * h

    if config.operation is OperationType.BUYER:
        payoff = np.maximum(terminal - k, 0.0)
        unhedged = n * terminal
        hedged = unhedged - n * h * payoff + premium_total
        benefit = unhedged - hedged  # ahorro de costo neto de prima
    else:
        payoff = np.maximum(k - terminal, 0.0)
        unhedged = n * terminal
        hedged = unhedged + n * h * payoff - premium_total
        benefit = hedged - unhedged  # ingreso adicional neto de prima

    if not all(np.all(np.isfinite(x)) for x in (payoff, unhedged, hedged, benefit)):
        raise ValueError("La estrategia genera resultados fuera del rango numérico.")
    return CoverageResult(
        config=config,
        source_run_id=source_run_id,
        source_seed=source.metadata.seed,
        source_n_scenarios=source.metadata.n_scenarios,
        horizon_days=operation_days,
        spot=source.metadata.spot,
        terminal_trm=terminal,
        result_unhedged_cop=unhedged,
        result_hedged_cop=hedged,
        net_benefit_cop=benefit,
        effective_rate_unhedged=unhedged / n,
        effective_rate_hedged=hedged / n,
        option_payoff_per_usd=payoff,
        premium_per_usd_at_maturity=premium_maturity,
        premium_total_at_maturity_cop=premium_total,
    )


def _stats(values: np.ndarray) -> dict:
    a = np.asarray(values, dtype=np.float64)
    qs = np.percentile(a, (5, 25, 50, 75, 95), method="linear")
    return {
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "std": float(np.std(a, ddof=1)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        **{f"p{p}": float(v) for p, v in zip((5, 25, 50, 75, 95), qs)},
    }


def summarize_coverage(result: CoverageResult) -> dict:
    """Estadísticos de resultado con/sin cobertura y beneficio neto."""
    benefit = result.net_benefit_cop
    return {
        "operation": result.config.operation.value,
        "result_label": result.label_result,
        "notional_usd": result.config.notional_usd,
        "coverage_ratio": result.config.coverage_ratio,
        "strike": result.config.strike,
        "option_type": result.config.required_option.value,
        "premium_method": result.config.premium_quote.method.value,
        "premium_source": result.config.premium_quote.source,
        "premium_per_usd_initial": result.config.premium_quote.premium_per_usd,
        "premium_per_usd_at_maturity": result.premium_per_usd_at_maturity,
        "premium_total_at_maturity_cop": result.premium_total_at_maturity_cop,
        "capitalize_premium": result.config.capitalize_premium,
        "source_run_id": result.source_run_id,
        "source_measure": Measure.HISTORICAL.value,
        "source_seed": result.source_seed,
        "n_scenarios": result.source_n_scenarios,
        "horizon_days": result.horizon_days,
        "spot": result.spot,
        "unhedged": _stats(result.result_unhedged_cop),
        "hedged": _stats(result.result_hedged_cop),
        "net_benefit": _stats(benefit),
        "effective_rate_unhedged": _stats(result.effective_rate_unhedged),
        "effective_rate_hedged": _stats(result.effective_rate_hedged),
        "probability_positive_net_benefit_pct": float(np.mean(benefit > 0) * 100),
    }


def extreme_scenario_table(result: CoverageResult) -> list[dict]:
    """Evalúa las cinco TRM percentiles y no percentiles independientes de resultado."""
    rows = []
    for p in (5, 25, 50, 75, 95):
        trm = float(np.percentile(result.terminal_trm, p, method="linear"))
        n = result.config.notional_usd
        h = result.config.coverage_ratio
        k = result.config.strike
        premium = result.premium_per_usd_at_maturity * n * h
        unhedged = n * trm
        if result.config.operation is OperationType.BUYER:
            payoff = max(trm - k, 0.0)
            hedged = unhedged - n * h * payoff + premium
            benefit = unhedged - hedged
        else:
            payoff = max(k - trm, 0.0)
            hedged = unhedged + n * h * payoff - premium
            benefit = hedged - unhedged
        rows.append({
            "percentile_trm": p,
            "trm_terminal_cop_usd": trm,
            "result_unhedged_cop": unhedged,
            "result_hedged_cop": hedged,
            "net_benefit_cop": benefit,
            "effective_rate_unhedged": unhedged / n,
            "effective_rate_hedged": hedged / n,
        })
    return rows


def compare_coverage_ratios(source, base_config: CoverageConfig, ratios=(0, .25, .5, .75, 1)):
    """Compara coberturas sobre el mismo vector de escenarios P."""
    results = []
    for ratio in ratios:
        config = replace(base_config, coverage_ratio=float(ratio))
        results.append(evaluate_coverage(source, config))
    ids = {r.source_run_id for r in results}
    if len(ids) != 1:
        raise RuntimeError("La comparación de porcentajes no reutilizó la misma corrida P.")
    return results


def make_manual_quote(
    operation: OperationType | str,
    premium_per_usd: float,
    rd_continuous: float = 0.0,
    source: str = "Prima ingresada manualmente",
) -> PremiumQuote:
    operation = OperationType(operation)
    option = OptionType.CALL if operation is OperationType.BUYER else OptionType.PUT
    return PremiumQuote(
        option_type=option,
        premium_per_usd=premium_per_usd,
        method=PremiumMethod.MANUAL,
        source=source,
        rd_continuous=rd_continuous,
        measure="MANUAL",
    )
