"""Valoración de opciones europeas FX bajo medida neutral al riesgo (Q).

Las tasas se reciben en la convención indicada y se convierten a composición
continua antes de simular y valorar con Garman-Kohlhagen.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import exp, isfinite, log, log1p, sqrt
from numbers import Real
from pathlib import Path
from statistics import NormalDist
from uuid import uuid4
import json
import secrets

import numpy as np

from .contracts import DAYS_PER_YEAR, DEFAULT_SCENARIOS, Measure, ScenarioMetadata

MAX_CELLS = 10_000_000
Z_975 = 1.959963984540054
_NORMAL = NormalDist()


class RateConvention(str, Enum):
    CONTINUOUS = "continuous"
    EFFECTIVE_ANNUAL = "effective_annual"


class OptionType(str, Enum):
    CALL = "call"
    PUT = "put"


def _finite(name: str, value) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} debe ser un número finito.")
    return float(value)


def to_continuous_rate(rate: float, convention: RateConvention | str) -> float:
    """Convierte una tasa efectiva anual a tasa continuamente compuesta."""
    rate = _finite("tasa", rate)
    try:
        convention = RateConvention(convention)
    except ValueError as exc:
        raise ValueError("Convención de tasa no reconocida.") from exc
    if convention is RateConvention.EFFECTIVE_ANNUAL:
        if rate <= -1:
            raise ValueError("La tasa efectiva anual debe ser mayor que -100 %.")
        return log1p(rate)
    return rate


@dataclass(frozen=True)
class OptionConfig:
    spot: float
    strike: float
    sigma: float
    rd_input: float
    rf_input: float
    horizon_days: int = 90
    n_scenarios: int = DEFAULT_SCENARIOS
    seed: int | None = None
    rd_convention: RateConvention = RateConvention.CONTINUOUS
    rf_convention: RateConvention = RateConvention.CONTINUOUS
    option_type: OptionType = OptionType.CALL

    def __post_init__(self):
        for name in ("spot", "strike", "sigma", "rd_input", "rf_input"):
            object.__setattr__(self, name, _finite(name, getattr(self, name)))
        if self.spot <= 0 or self.strike <= 0:
            raise ValueError("El spot y el strike deben ser positivos.")
        if self.sigma < 0:
            raise ValueError("La volatilidad debe ser no negativa.")
        try:
            object.__setattr__(self, "rd_convention", RateConvention(self.rd_convention))
            object.__setattr__(self, "rf_convention", RateConvention(self.rf_convention))
            object.__setattr__(self, "option_type", OptionType(self.option_type))
        except ValueError as exc:
            raise ValueError("Convención de tasas o tipo de opción inválido.") from exc
        # Ejecuta las validaciones de conversión desde la construcción.
        _ = self.rd_continuous
        _ = self.rf_continuous
        for name in ("horizon_days", "n_scenarios"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} debe ser un entero positivo.")
        if self.n_scenarios < 2:
            raise ValueError("Se requieren al menos dos escenarios para estimar el error estándar.")
        if (self.horizon_days + 1) * self.n_scenarios > MAX_CELLS:
            raise ValueError(f"La matriz supera {MAX_CELLS:,} precios; reduzca días o escenarios.")
        if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**128):
            raise ValueError("La semilla debe ser un entero entre 0 y 2^128−1.")

    @property
    def rd_continuous(self) -> float:
        return to_continuous_rate(self.rd_input, self.rd_convention)

    @property
    def rf_continuous(self) -> float:
        return to_continuous_rate(self.rf_input, self.rf_convention)

    @property
    def maturity(self) -> float:
        return self.horizon_days / DAYS_PER_YEAR

    @property
    def discount_domestic(self) -> float:
        try:
            value = exp(-self.rd_continuous * self.maturity)
        except OverflowError as exc:
            raise ValueError("La tasa doméstica produce un factor de descuento fuera del rango numérico.") from exc
        if not isfinite(value):
            raise ValueError("Factor de descuento doméstico no finito.")
        return value


@dataclass(frozen=True, eq=False)
class OptionSimulationResult:
    config: OptionConfig
    metadata: ScenarioMetadata
    paths: np.ndarray
    call_payoffs: np.ndarray
    put_payoffs: np.ndarray

    def __post_init__(self):
        c, m = self.config, self.metadata
        if (m.measure is not Measure.RISK_NEUTRAL or m.horizon_days != c.horizon_days
                or m.n_scenarios != c.n_scenarios or m.spot != c.spot or m.seed != c.seed or c.seed is None):
            raise ValueError("Metadatos incompatibles: la valoración exige escenarios Q y configuración coincidente.")
        paths = np.asarray(self.paths, dtype=np.float64)
        call = np.asarray(self.call_payoffs, dtype=np.float64)
        put = np.asarray(self.put_payoffs, dtype=np.float64)
        if paths.shape != (c.n_scenarios, c.horizon_days + 1):
            raise ValueError("Dimensiones de trayectorias incompatibles.")
        if call.shape != (c.n_scenarios,) or put.shape != (c.n_scenarios,):
            raise ValueError("Dimensiones de payoffs incompatibles.")
        if not np.all(np.isfinite(paths)) or np.any(paths <= 0) or not np.all(paths[:, 0] == c.spot):
            raise ValueError("Trayectorias inválidas.")
        if not np.all(np.isfinite(call)) or not np.all(np.isfinite(put)) or np.any(call < 0) or np.any(put < 0):
            raise ValueError("Payoffs inválidos.")
        np.testing.assert_allclose(call, np.maximum(paths[:, -1] - c.strike, 0.0), rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(put, np.maximum(c.strike - paths[:, -1], 0.0), rtol=1e-12, atol=1e-10)
        # Inmutabilidad real: un array respaldado por bytes no permite reactivar WRITEABLE.
        object.__setattr__(self, "paths", np.frombuffer(paths.tobytes(order="C"), dtype=np.float64).reshape(paths.shape))
        object.__setattr__(self, "call_payoffs", np.frombuffer(call.tobytes(), dtype=np.float64))
        object.__setattr__(self, "put_payoffs", np.frombuffer(put.tobytes(), dtype=np.float64))

    @property
    def terminal(self) -> np.ndarray:
        return self.paths[:, -1]

    def payoffs(self, option_type: OptionType | str) -> np.ndarray:
        option_type = OptionType(option_type)
        return self.call_payoffs if option_type is OptionType.CALL else self.put_payoffs


@dataclass(frozen=True)
class OptionMetrics:
    option_type: OptionType
    mc_price: float
    bsm_price: float
    absolute_difference: float
    percentage_difference: float | None
    standard_error: float
    ci95_low: float
    ci95_high: float
    payoff_mean: float
    payoff_std: float
    bsm_inside_mc_ci95: bool
    d1: float | None
    d2: float | None


@dataclass(frozen=True)
class OptionValuation:
    config: OptionConfig
    metadata: ScenarioMetadata
    call: OptionMetrics
    put: OptionMetrics
    selected_type: OptionType
    call_put_parity_bsm_residual: float
    call_put_parity_mc_residual_vs_sample_forward: float

    @property
    def selected(self) -> OptionMetrics:
        return self.call if self.selected_type is OptionType.CALL else self.put


def simulate_risk_neutral(config: OptionConfig) -> OptionSimulationResult:
    """Simula diariamente S bajo Q: drift = rd_continuous - rf_continuous."""
    c = config
    if c.seed is None:
        c = OptionConfig(c.spot, c.strike, c.sigma, c.rd_input, c.rf_input,
                         c.horizon_days, c.n_scenarios, secrets.randbits(128),
                         c.rd_convention, c.rf_convention, c.option_type)
    dt = 1 / DAYS_PER_YEAR
    drift = (c.rd_continuous - c.rf_continuous - 0.5 * c.sigma**2) * dt
    diffusion = c.sigma * sqrt(dt)
    rng = np.random.Generator(np.random.PCG64(c.seed))
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            z = rng.standard_normal((c.n_scenarios, c.horizon_days))
            z *= diffusion
            z += drift
            np.cumsum(z, axis=1, out=z)
            z += log(c.spot)
            np.exp(z, out=z)
            paths = np.empty((c.n_scenarios, c.horizon_days + 1), dtype=np.float64)
            paths[:, 0] = c.spot
            paths[:, 1:] = z
            terminal = paths[:, -1]
            call = np.maximum(terminal - c.strike, 0.0)
            put = np.maximum(c.strike - terminal, 0.0)
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("Parámetros generan precios fuera del rango numérico.") from exc
    if not np.all(np.isfinite(call)) or not np.all(np.isfinite(put)):
        raise ValueError("Payoffs fuera del rango numérico.")
    metadata = ScenarioMetadata(uuid4().hex, Measure.RISK_NEUTRAL, c.horizon_days,
                                c.n_scenarios, c.spot, c.seed)
    return OptionSimulationResult(c, metadata, paths, call, put)


def _garman_kohlhagen(config: OptionConfig, option_type: OptionType) -> tuple[float, float | None, float | None]:
    """Precio exacto de opción FX europea (Black-Scholes-Merton para divisas)."""
    c = config
    t, rd, rf, sigma = c.maturity, c.rd_continuous, c.rf_continuous, c.sigma
    try:
        df_d = exp(-rd * t)
        df_f = exp(-rf * t)
        if sigma == 0:
            forward_terminal = c.spot * exp((rd - rf) * t)
            payoff = max(forward_terminal - c.strike, 0.0) if option_type is OptionType.CALL else max(c.strike - forward_terminal, 0.0)
            return df_d * payoff, None, None
        vol_t = sigma * sqrt(t)
        d1 = (log(c.spot / c.strike) + (rd - rf + 0.5 * sigma**2) * t) / vol_t
        d2 = d1 - vol_t
        if option_type is OptionType.CALL:
            price = c.spot * df_f * _NORMAL.cdf(d1) - c.strike * df_d * _NORMAL.cdf(d2)
        else:
            price = c.strike * df_d * _NORMAL.cdf(-d2) - c.spot * df_f * _NORMAL.cdf(-d1)
    except (OverflowError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("No fue posible calcular Garman-Kohlhagen con estos parámetros.") from exc
    if not isfinite(price):
        raise ValueError("La prima teórica no es finita.")
    # Elimina negativos minúsculos por redondeo de punto flotante.
    return max(0.0, price), d1, d2


def _metrics(result: OptionSimulationResult, option_type: OptionType) -> OptionMetrics:
    c = result.config
    payoffs = result.payoffs(option_type)
    try:
        with np.errstate(over="raise", invalid="raise"):
            discounted = payoffs * c.discount_domestic
            mc = float(np.mean(discounted))
            se = float(np.std(discounted, ddof=1) / sqrt(c.n_scenarios))
    except FloatingPointError as exc:
        raise ValueError("El descuento o los payoffs producen resultados fuera del rango numérico.") from exc
    if not isfinite(mc) or not isfinite(se):
        raise ValueError("La prima Monte Carlo o su error estándar no son finitos.")
    low, high = mc - Z_975 * se, mc + Z_975 * se
    bsm, d1, d2 = _garman_kohlhagen(c, option_type)
    difference = abs(mc - bsm)
    pct = difference / abs(bsm) * 100 if bsm > 1e-14 else None
    return OptionMetrics(option_type, mc, bsm, difference, pct, se, low, high,
                         float(np.mean(payoffs)), float(np.std(payoffs, ddof=1)),
                         low <= bsm <= high, d1, d2)


def value_options(result: OptionSimulationResult) -> OptionValuation:
    """Valora Call y Put con las mismas trayectorias Q y compara con BSM."""
    c = result.config
    call = _metrics(result, OptionType.CALL)
    put = _metrics(result, OptionType.PUT)
    parity_theoretical = (c.spot * exp(-c.rf_continuous * c.maturity)
                          - c.strike * exp(-c.rd_continuous * c.maturity))
    parity_bsm = call.bsm_price - put.bsm_price - parity_theoretical
    parity_mc_sample = (call.mc_price - put.mc_price
                        - c.discount_domestic * (float(np.mean(result.terminal)) - c.strike))
    return OptionValuation(c, result.metadata, call, put, c.option_type,
                           float(parity_bsm), float(parity_mc_sample))


def save_option_result(result: OptionSimulationResult, path) -> None:
    """Guarda las trayectorias Q y payoffs sin pickle."""
    c = result.config
    payload = {
        "format_version": 1,
        "config": {
            "spot": c.spot, "strike": c.strike, "sigma": c.sigma,
            "rd_input": c.rd_input, "rf_input": c.rf_input,
            "horizon_days": c.horizon_days, "n_scenarios": c.n_scenarios,
            "seed": c.seed, "rd_convention": c.rd_convention.value,
            "rf_convention": c.rf_convention.value, "option_type": c.option_type.value,
        },
        "metadata": {"run_id": result.metadata.run_id, "measure": result.metadata.measure.value,
                     "horizon_days": result.metadata.horizon_days,
                     "n_scenarios": result.metadata.n_scenarios,
                     "spot": result.metadata.spot, "seed": result.metadata.seed},
    }
    with Path(path).open("wb") as f:
        np.savez_compressed(f, paths=result.paths, call_payoffs=result.call_payoffs,
                            put_payoffs=result.put_payoffs, metadata=json.dumps(payload))


def load_option_result(path) -> OptionSimulationResult:
    with np.load(path, allow_pickle=False) as f:
        payload = json.loads(str(f["metadata"].item()))
        if payload.get("format_version") != 1:
            raise ValueError("Formato de simulación de opciones no soportado.")
        c = OptionConfig(**payload["config"])
        m = payload["metadata"]
        metadata = ScenarioMetadata(m["run_id"], Measure(m["measure"]), m["horizon_days"],
                                    m["n_scenarios"], m["spot"], m["seed"])
        return OptionSimulationResult(c, metadata, f["paths"], f["call_payoffs"], f["put_payoffs"])
