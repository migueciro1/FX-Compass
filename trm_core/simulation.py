"""Motor MBG histórico (P). Paso calendario exacto; sin datos ni servicios externos."""
from dataclasses import dataclass
from math import exp, expm1, sqrt, log, isfinite
from numbers import Real
from statistics import NormalDist
from pathlib import Path
from uuid import uuid4
import secrets
import json
import numpy as np
from .contracts import DEFAULT_SCENARIOS, DAYS_PER_YEAR, Measure, ScenarioMetadata, require_coverage_source

PERCENTILES = (5, 25, 50, 75, 95)
MAX_CELLS = 10_000_000  # 80 MB por matriz float64; protege memoria local.


def _finite(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f'{name} debe ser un número finito.')
    return float(value)


@dataclass(frozen=True)
class SimulationConfig:
    spot: float
    mu: float
    sigma: float
    horizon_days: int = 90
    n_scenarios: int = DEFAULT_SCENARIOS
    seed: int | None = None

    def __post_init__(self):
        for name in ('spot', 'mu', 'sigma'):
            object.__setattr__(self, name, _finite(name, getattr(self, name)))
        if self.spot <= 0 or self.sigma < 0:
            raise ValueError('Spot debe ser positivo y volatilidad no negativa.')
        for name in ('horizon_days', 'n_scenarios'):
            v = getattr(self, name)
            if type(v) is not int or v < 1:
                raise ValueError(f'{name} debe ser entero positivo.')
        if self.n_scenarios < 2:
            raise ValueError('Se necesitan al menos dos escenarios para desviación muestral.')
        if (self.horizon_days + 1) * self.n_scenarios > MAX_CELLS:
            raise ValueError(f'La matriz supera {MAX_CELLS:,} precios; reduzca días o escenarios.')
        if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**128):
            raise ValueError('Semilla debe ser entero entre 0 y 2^128−1.')


@dataclass(frozen=True, eq=False)
class SimulationResult:
    config: SimulationConfig
    metadata: ScenarioMetadata
    paths: np.ndarray  # filas = escenarios, columnas = días 0...D

    def __post_init__(self):
        c, m = self.config, self.metadata
        if (m.measure is not Measure.HISTORICAL or m.horizon_days != c.horizon_days
                or m.n_scenarios != c.n_scenarios or m.spot != c.spot or m.seed != c.seed or c.seed is None):
            raise ValueError('Metadatos de simulación incompatibles.')
        a = np.asarray(self.paths, dtype=np.float64)
        if a.shape != (c.n_scenarios, c.horizon_days + 1) or not np.all(np.isfinite(a)) or np.any(a <= 0) or not np.all(a[:, 0] == c.spot):
            raise ValueError('Trayectorias inválidas o incompatibles con configuración.')
        # El buffer bytes impide reactivar WRITEABLE y alterar el escenario aprobado.
        immutable = np.frombuffer(a.tobytes(order='C'), dtype=np.float64).reshape(a.shape)
        object.__setattr__(self, 'paths', immutable)

    @property
    def terminal(self):
        return self.paths[:, -1]

    def coverage_terminal(self, operation_days: int):
        require_coverage_source(self.metadata, operation_days)
        return self.terminal


def simulate(config: SimulationConfig) -> SimulationResult:
    """Simula cada incremento diario; conserva día cero y cada escenario."""
    c = config
    if c.seed is None:
        c = SimulationConfig(c.spot, c.mu, c.sigma, c.horizon_days, c.n_scenarios, secrets.randbits(128))
    rng = np.random.Generator(np.random.PCG64(c.seed))
    dt = 1 / DAYS_PER_YEAR
    try:
        with np.errstate(over='raise', invalid='raise', under='ignore'):
            z = rng.standard_normal((c.n_scenarios, c.horizon_days))
            z *= c.sigma * sqrt(dt)
            z += (c.mu - c.sigma**2 / 2) * dt
            np.cumsum(z, axis=1, out=z)
            z += log(c.spot)
            np.exp(z, out=z)
            paths = np.empty((c.n_scenarios, c.horizon_days + 1))
            paths[:, 0] = c.spot
            paths[:, 1:] = z
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError('Parámetros generan precios fuera del rango numérico.') from exc
    m = ScenarioMetadata(uuid4().hex, Measure.HISTORICAL, c.horizon_days, c.n_scenarios, c.spot, c.seed)
    return SimulationResult(c, m, paths)


def statistics(result: SimulationResult) -> dict:
    x = result.terminal
    q = np.percentile(x, PERCENTILES, method='linear')
    return {'mean': float(np.mean(x)), 'median': float(np.median(x)), 'std': float(np.std(x, ddof=1)),
            'min': float(np.min(x)), 'max': float(np.max(x)),
            **{f'p{p}': float(v) for p, v in zip(PERCENTILES, q)}}


def theoretical(config: SimulationConfig) -> dict:
    """Momentos y cuantiles exactos de S_T lognormal, no extremos muestrales."""
    c = config; t = c.horizon_days / DAYS_PER_YEAR
    mean = c.spot * exp(c.mu * t)
    center = log(c.spot) + (c.mu - c.sigma**2 / 2) * t
    scale = c.sigma * sqrt(t)
    return {'mean': mean, 'median': exp(center), 'std': mean * sqrt(expm1(c.sigma**2 * t)),
            **{f'p{p}': exp(center + scale * NormalDist().inv_cdf(p/100)) for p in PERCENTILES}}


def mean_validation(result: SimulationResult) -> dict:
    stats = statistics(result); ref = theoretical(result.config)
    se = ref['std'] / sqrt(result.config.n_scenarios)
    error = stats['mean'] - ref['mean']
    return {'mean_error': error, 'relative_error_pct': 100 * error / ref['mean'],
            'theoretical_standard_error': se, 'z_score': error / se if se else None,
            'mean_reference_95_low': ref['mean'] - 1.96*se,
            'mean_reference_95_high': ref['mean'] + 1.96*se}


def save_result(result: SimulationResult, path):
    """Formato local sin pickle; conserva exactamente todos los precios e ID."""
    from dataclasses import asdict
    payload = {'config': asdict(result.config), 'metadata': asdict(result.metadata), 'format_version': 1}
    with Path(path).open('wb') as f:
        np.savez_compressed(f, paths=result.paths, metadata=json.dumps(payload))


def load_result(path) -> SimulationResult:
    with np.load(path, allow_pickle=False) as f:
        d = json.loads(str(f['metadata'].item()))
        if d['format_version'] != 1:
            raise ValueError('Formato de simulación no soportado.')
        c = SimulationConfig(**d['config']); m = d['metadata']; m['measure'] = Measure(m['measure'])
        return SimulationResult(c, ScenarioMetadata(**m), f['paths'])
