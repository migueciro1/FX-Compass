"""Funcionalidades financieras adicionales de la aplicación TRM.

Incluye forwards FX, VaR/CVaR empíricos sobre escenarios históricos P,
sensibilidad de primas, griegas Garman-Kohlhagen y comparación de strikes.
Las tasas recibidas son continuamente compuestas y los precios están en COP/USD.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, erf, exp, isfinite, log, pi, sqrt
from numbers import Real
from typing import Iterable

import numpy as np
import pandas as pd

from .contracts import DAYS_PER_YEAR, Measure, require_coverage_source


def _finite(name: str, value: Real) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not isfinite(float(value)):
        raise ValueError(f"{name} debe ser un número finito.")
    return float(value)


def _validate_market(spot: float, strike: float, sigma: float, rd: float, rf: float, days: int):
    vals = {"spot": spot, "strike": strike, "sigma": sigma, "rd": rd, "rf": rf}
    v = {k: _finite(k, x) for k, x in vals.items()}
    if v["spot"] <= 0 or v["strike"] <= 0:
        raise ValueError("Spot y strike deben ser positivos.")
    if v["sigma"] < 0:
        raise ValueError("La volatilidad no puede ser negativa.")
    if type(days) is not int or days <= 0:
        raise ValueError("El vencimiento debe ser un entero positivo de días.")
    return v


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _pdf(x: float) -> float:
    return exp(-0.5 * x * x) / sqrt(2.0 * pi)


def garman_kohlhagen_price(
    spot: float, strike: float, sigma: float, rd: float, rf: float,
    horizon_days: int, option_type: str,
) -> float:
    """Precio Garman-Kohlhagen de Call/Put europea, COP por USD."""
    v = _validate_market(spot, strike, sigma, rd, rf, horizon_days)
    option_type = str(option_type).lower()
    if option_type not in {"call", "put"}:
        raise ValueError("option_type debe ser 'call' o 'put'.")
    s, k, vol, r_d, r_f = v["spot"], v["strike"], v["sigma"], v["rd"], v["rf"]
    t = horizon_days / DAYS_PER_YEAR
    df_d, df_f = exp(-r_d * t), exp(-r_f * t)
    if vol == 0:
        fwd = s * exp((r_d - r_f) * t)
        payoff = max(fwd - k, 0.0) if option_type == "call" else max(k - fwd, 0.0)
        return df_d * payoff
    vol_t = vol * sqrt(t)
    d1 = (log(s / k) + (r_d - r_f + 0.5 * vol * vol) * t) / vol_t
    d2 = d1 - vol_t
    if option_type == "call":
        price = s * df_f * _cdf(d1) - k * df_d * _cdf(d2)
    else:
        price = k * df_d * _cdf(-d2) - s * df_f * _cdf(-d1)
    if not isfinite(price):
        raise ValueError("La prima calculada no es finita.")
    return max(0.0, price)


def fx_forward_price(spot: float, rd: float, rf: float, horizon_days: int) -> float:
    """Forward teórico FX: F0 = S0 exp((rd-rf)T), sin basis ni costos."""
    s = _finite("spot", spot)
    r_d = _finite("rd", rd)
    r_f = _finite("rf", rf)
    if s <= 0:
        raise ValueError("El spot debe ser positivo.")
    if type(horizon_days) is not int or horizon_days <= 0:
        raise ValueError("El vencimiento debe ser un entero positivo de días.")
    t = horizon_days / DAYS_PER_YEAR
    try:
        fwd = s * exp((r_d - r_f) * t)
    except OverflowError as exc:
        raise ValueError("El forward excede el rango numérico.") from exc
    if not isfinite(fwd) or fwd <= 0:
        raise ValueError("El forward calculado no es válido.")
    return fwd


@dataclass(frozen=True)
class ForwardHedgeResult:
    forward_rate: float
    source_run_id: str
    notional_usd: float
    coverage_ratio: float
    buyer_cost_unhedged: np.ndarray
    buyer_cost_forward: np.ndarray
    seller_income_unhedged: np.ndarray
    seller_income_forward: np.ndarray

    def __post_init__(self):
        for name in ("buyer_cost_unhedged", "buyer_cost_forward", "seller_income_unhedged", "seller_income_forward"):
            arr = np.asarray(getattr(self, name), dtype=np.float64)
            if arr.ndim != 1 or arr.size < 2 or not np.all(np.isfinite(arr)):
                raise ValueError(f"Vector {name} inválido.")
            object.__setattr__(self, name, np.frombuffer(arr.tobytes(order="C"), dtype=np.float64))


def evaluate_forward_hedge(
    source, *, notional_usd: float, coverage_ratio: float,
    rd: float, rf: float, horizon_days: int | None = None,
) -> ForwardHedgeResult:
    """Evalúa forward comprador/vendedor sobre el vector terminal histórico P."""
    days = horizon_days or source.metadata.horizon_days
    run_id = require_coverage_source(source.metadata, days)
    n = _finite("notional_usd", notional_usd)
    h = _finite("coverage_ratio", coverage_ratio)
    if n <= 0 or not 0 <= h <= 1:
        raise ValueError("El nominal debe ser positivo y la cobertura estar entre 0 y 1.")
    spot = float(source.metadata.spot)
    fwd = fx_forward_price(spot, rd, rf, days)
    terminal = np.asarray(source.coverage_terminal(days), dtype=np.float64)
    if terminal.ndim != 1 or terminal.size != source.metadata.n_scenarios or not np.all(np.isfinite(terminal)):
        raise ValueError("Los escenarios P terminales no son válidos.")
    unhedged = n * terminal
    forward_result = n * (h * fwd + (1.0 - h) * terminal)
    return ForwardHedgeResult(
        forward_rate=fwd, source_run_id=run_id, notional_usd=n, coverage_ratio=h,
        buyer_cost_unhedged=unhedged, buyer_cost_forward=forward_result,
        seller_income_unhedged=unhedged, seller_income_forward=forward_result,
    )


def var_cvar(losses: Iterable[float], confidence: float = 0.95) -> dict[str, float]:
    """VaR empírico y CVaR como media de la cola superior de pérdidas.

    CVaR usa los peores ceil((1-confidence)*N) resultados de la muestra,
    lo que fija exactamente el tamaño de la cola empírica.
    """
    a = np.asarray(list(losses), dtype=np.float64)
    if a.ndim != 1 or a.size < 2 or not np.all(np.isfinite(a)):
        raise ValueError("Las pérdidas deben ser un vector finito con al menos dos datos.")
    c = _finite("confidence", confidence)
    if not 0 < c < 1:
        raise ValueError("El nivel de confianza debe estar entre 0 y 1.")
    var = float(np.quantile(a, c, method="linear"))
    tail_n = max(1, int(ceil((1.0 - c) * a.size - 1e-12)))
    worst = np.partition(a, a.size - tail_n)[-tail_n:]
    cvar = float(np.mean(worst))
    return {
        "confidence": c,
        "var": var,
        "cvar": cvar,
        "expected_loss": float(np.mean(a)),
        "probability_positive_loss": float(np.mean(a > 0.0)),
        "tail_observations": tail_n,
        "n_scenarios": int(a.size),
    }


def build_risk_table(source, coverage_bundle, forward: ForwardHedgeResult,
                     confidence_levels: tuple[float, ...] = (0.95, 0.99)) -> pd.DataFrame:
    """Compara VaR/CVaR para importador/exportador y tres estrategias.

    Pérdida comprador = costo total - M*S0.
    Pérdida vendedor = M*S0 - ingreso total.
    El benchmark es el valor COP de la operación al spot inicial.
    """
    if source.metadata.measure is not Measure.HISTORICAL:
        raise ValueError("VaR/CVaR de cobertura debe utilizar escenarios históricos P.")
    if coverage_bundle.buyer.source_run_id != source.metadata.run_id or coverage_bundle.seller.source_run_id != source.metadata.run_id:
        raise ValueError("La cobertura no corresponde a la simulación P vigente.")
    if forward.source_run_id != source.metadata.run_id:
        raise ValueError("El forward no corresponde a la simulación P vigente.")
    if not np.isclose(coverage_bundle.buyer.config.notional_usd, coverage_bundle.seller.config.notional_usd):
        raise ValueError("El nominal del comprador y vendedor debe coincidir para comparar VaR/CVaR.")
    if not np.isclose(coverage_bundle.buyer.config.coverage_ratio, coverage_bundle.seller.config.coverage_ratio):
        raise ValueError("El porcentaje cubierto del comprador y vendedor debe coincidir.")
    if not np.isclose(forward.notional_usd, coverage_bundle.buyer.config.notional_usd):
        raise ValueError("El nominal del Forward no coincide con las coberturas de opciones.")
    if not np.isclose(forward.coverage_ratio, coverage_bundle.buyer.config.coverage_ratio):
        raise ValueError("El porcentaje del Forward no coincide con las coberturas de opciones.")
    base = float(coverage_bundle.buyer.config.notional_usd * source.metadata.spot)
    rows: list[dict] = []
    strategies = [
        ("Comprador", "Sin cobertura", coverage_bundle.buyer.result_unhedged_cop, "buyer"),
        ("Comprador", "Call", coverage_bundle.buyer.result_hedged_cop, "buyer"),
        ("Comprador", "Forward", forward.buyer_cost_forward, "buyer"),
        ("Vendedor", "Sin cobertura", coverage_bundle.seller.result_unhedged_cop, "seller"),
        ("Vendedor", "Put", coverage_bundle.seller.result_hedged_cop, "seller"),
        ("Vendedor", "Forward", forward.seller_income_forward, "seller"),
    ]
    for operation, strategy, result, side in strategies:
        loss = np.asarray(result, dtype=np.float64) - base if side == "buyer" else base - np.asarray(result, dtype=np.float64)
        for confidence in confidence_levels:
            metrics = var_cvar(loss, confidence)
            rows.append({
                "Operación": operation, "Estrategia": strategy,
                "Confianza": confidence, "VaR (COP)": metrics["var"],
                "CVaR (COP)": metrics["cvar"],
                "Pérdida media (COP)": metrics["expected_loss"],
                "Probabilidad de pérdida (%)": metrics["probability_positive_loss"] * 100,
                "Observaciones de cola": metrics["tail_observations"],
                "Escenarios": metrics["n_scenarios"],
                "ID simulación P": source.metadata.run_id,
            })
    return pd.DataFrame(rows)


def garman_kohlhagen_greeks(
    spot: float, strike: float, sigma: float, rd: float, rf: float,
    horizon_days: int,
) -> pd.DataFrame:
    """Griegas analíticas Call/Put para Garman-Kohlhagen.

    Delta por COP/USD; Gamma por (COP/USD)^2; Vega y Rho se reportan
    por un punto porcentual; Theta por día calendario.
    """
    v = _validate_market(spot, strike, sigma, rd, rf, horizon_days)
    s, k, vol, r_d, r_f = v["spot"], v["strike"], v["sigma"], v["rd"], v["rf"]
    if vol <= 0:
        raise ValueError("Las griegas requieren volatilidad estrictamente positiva.")
    t = horizon_days / DAYS_PER_YEAR
    root_t = sqrt(t)
    vol_root_t = vol * root_t
    df_d, df_f = exp(-r_d * t), exp(-r_f * t)
    d1 = (log(s / k) + (r_d - r_f + 0.5 * vol * vol) * t) / vol_root_t
    d2 = d1 - vol_root_t
    pdf = _pdf(d1)
    gamma = df_f * pdf / (s * vol_root_t)
    vega = s * df_f * pdf * root_t / 100.0
    common_theta = -s * df_f * pdf * vol / (2.0 * root_t)
    rows = []
    for option in ("Call", "Put"):
        if option == "Call":
            price = garman_kohlhagen_price(s, k, vol, r_d, r_f, horizon_days, "call")
            delta = df_f * _cdf(d1)
            theta = common_theta + r_f * s * df_f * _cdf(d1) - r_d * k * df_d * _cdf(d2)
            rho_d = k * t * df_d * _cdf(d2) / 100.0
            rho_f = -s * t * df_f * _cdf(d1) / 100.0
        else:
            price = garman_kohlhagen_price(s, k, vol, r_d, r_f, horizon_days, "put")
            delta = df_f * (_cdf(d1) - 1.0)
            theta = common_theta - r_f * s * df_f * _cdf(-d1) + r_d * k * df_d * _cdf(-d2)
            rho_d = -k * t * df_d * _cdf(-d2) / 100.0
            rho_f = s * t * df_f * _cdf(-d1) / 100.0
        rows.append({
            "Opción": option, "Prima (COP/USD)": price,
            "Delta": delta, "Gamma": gamma,
            "Vega por 1 pp (COP/USD)": vega,
            "Theta por día (COP/USD)": theta / DAYS_PER_YEAR,
            "Rho doméstica por 1 pp (COP/USD)": rho_d,
            "Rho extranjera por 1 pp (COP/USD)": rho_f,
            "d1": d1, "d2": d2,
        })
    return pd.DataFrame(rows)


def sensitivity_values(variable: str, base: float) -> np.ndarray:
    """Cinco puntos de sensibilidad one-factor-at-a-time alrededor del base."""
    x = _finite("valor base", base)
    if variable in {"spot", "strike"}:
        vals = x * np.array([0.80, 0.90, 1.00, 1.10, 1.20])
    elif variable == "sigma":
        vals = np.maximum(0.0, x + np.array([-0.04, -0.02, 0.0, 0.02, 0.04]))
    elif variable in {"rd", "rf"}:
        vals = x + np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
    elif variable == "horizon_days":
        vals = np.array([max(1, round(x * f)) for f in (0.50, 0.75, 1.00, 1.25, 1.50)], dtype=float)
    else:
        raise ValueError("Variable de sensibilidad no reconocida.")
    return np.unique(vals.astype(float))


def premium_sensitivity(
    *, spot: float, strike: float, sigma: float, rd: float, rf: float,
    horizon_days: int, variable: str,
) -> pd.DataFrame:
    """Sensibilidad one-factor-at-a-time: cambia una variable y fija las demás."""
    v = _validate_market(spot, strike, sigma, rd, rf, horizon_days)
    base_map = {"spot": v["spot"], "strike": v["strike"], "sigma": v["sigma"],
                "rd": v["rd"], "rf": v["rf"], "horizon_days": float(horizon_days)}
    values = sensitivity_values(variable, base_map[variable])
    rows = []
    for x in values:
        args = dict(spot=v["spot"], strike=v["strike"], sigma=v["sigma"],
                    rd=v["rd"], rf=v["rf"], horizon_days=horizon_days)
        if variable == "horizon_days":
            args[variable] = int(x)
        else:
            args[variable] = float(x)
        call = garman_kohlhagen_price(**args, option_type="call")
        put = garman_kohlhagen_price(**args, option_type="put")
        rows.append({"Variable": variable, "Valor": float(x), "Call (COP/USD)": call,
                     "Put (COP/USD)": put, "Base": bool(np.isclose(x, base_map[variable]))})
    return pd.DataFrame(rows)


def strike_comparison(
    terminal_trm: Iterable[float], *, spot: float, sigma: float, rd: float, rf: float,
    horizon_days: int, notional_usd: float, coverage_ratio: float,
    operation: str, strikes: Iterable[float], confidence: float = 0.95,
    source_run_id: str = "no especificado",
    capitalize_premium: bool = True,
) -> pd.DataFrame:
    """Compara distintos strikes revalorando prima bajo Q y liquidando en P."""
    strike_values = np.asarray(list(strikes), dtype=np.float64)
    if strike_values.ndim != 1 or strike_values.size == 0:
        raise ValueError("Se requiere al menos un strike.")
    _validate_market(spot, float(strike_values[0]), sigma, rd, rf, horizon_days)
    terminal = np.asarray(list(terminal_trm), dtype=np.float64)
    n = _finite("notional_usd", notional_usd)
    h = _finite("coverage_ratio", coverage_ratio)
    op = str(operation).lower()
    if op not in {"buyer", "seller"}:
        raise ValueError("operation debe ser buyer o seller.")
    if n <= 0 or not 0 <= h <= 1:
        raise ValueError("Nominal o porcentaje de cobertura inválido.")
    if terminal.ndim != 1 or terminal.size < 2 or not np.all(np.isfinite(terminal)) or np.any(terminal <= 0):
        raise ValueError("Se requieren al menos dos escenarios P positivos y finitos.")
    if strike_values.ndim != 1 or strike_values.size == 0 or not np.all(np.isfinite(strike_values)) or np.any(strike_values <= 0):
        raise ValueError("Todos los strikes deben ser positivos y finitos.")
    t = horizon_days / DAYS_PER_YEAR
    base = n * spot
    rows = []
    for k in strike_values:
        opt = "call" if op == "buyer" else "put"
        premium = garman_kohlhagen_price(spot, float(k), sigma, rd, rf, horizon_days, opt)
        premium_maturity = premium * exp(rd * t) if capitalize_premium else premium
        if op == "buyer":
            payoff = np.maximum(terminal - k, 0.0)
            hedged = n * terminal - n * h * payoff + n * h * premium_maturity
            losses = hedged - base
            floor_cap = k + premium_maturity
            effective_label = "Techo efectivo (COP/USD)"
        else:
            payoff = np.maximum(k - terminal, 0.0)
            hedged = n * terminal + n * h * payoff - n * h * premium_maturity
            losses = base - hedged
            floor_cap = k - premium_maturity
            effective_label = "Piso efectivo (COP/USD)"
        risk = var_cvar(losses, confidence)
        rows.append({
            "Operación": "Comprador" if op == "buyer" else "Vendedor",
            "Strike (COP/USD)": float(k), "Prima inicial (COP/USD)": premium,
            "Prima al vencimiento (COP/USD)": premium_maturity,
            "Resultado medio cubierto (COP)": float(np.mean(hedged)),
            "Desviación estándar (COP)": float(np.std(hedged, ddof=1)),
            "VaR (COP)": risk["var"], "CVaR (COP)": risk["cvar"],
            effective_label: float(floor_cap) if h == 1.0 else None,
            "Tasa límite fracción cubierta (COP/USD)": float(floor_cap) if h > 0 else None,
            "Cobertura (fracción)": h, "Confianza": confidence,
            "Capitaliza prima": capitalize_premium, "ID escenarios P": source_run_id,
        })
    return pd.DataFrame(rows)
