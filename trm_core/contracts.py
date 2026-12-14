"""Contratos de arquitectura; no generan escenarios ni calculan primas."""
from dataclasses import dataclass
from enum import Enum
from math import isfinite

DEFAULT_SCENARIOS = 5000
DAYS_PER_YEAR = 365

class Measure(str, Enum):
    HISTORICAL = "P"
    RISK_NEUTRAL = "Q"

@dataclass(frozen=True)
class ScenarioMetadata:
    run_id: str
    measure: Measure
    horizon_days: int
    n_scenarios: int
    spot: float
    seed: int | None = None

    def __post_init__(self):
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("Se requiere identificador de ejecución.")
        if not isinstance(self.measure, Measure):
            raise ValueError("Medida inválida.")
        for name in ("horizon_days", "n_scenarios"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} debe ser un entero positivo.")
        if isinstance(self.spot, bool) or not isinstance(self.spot, (float, int)) or not isfinite(self.spot) or self.spot <= 0:
            raise ValueError("Spot debe ser positivo y finito.")
        if self.seed is not None and (type(self.seed) is not int or self.seed < 0):
            raise ValueError("Semilla debe ser un entero no negativo.")


def require_coverage_source(source: ScenarioMetadata, operation_days: int) -> str:
    """Exige medida histórica y vencimiento exacto; devuelve el ID a reutilizar.

    El motor de cobertura futuro deberá recuperar el vector terminal inmutable
    de este ID. Esta función valida metadatos, no comprueba aún los vectores.
    """
    if type(operation_days) is not int or operation_days <= 0:
        raise ValueError("Horizonte de operación inválido.")
    if source.measure is not Measure.HISTORICAL:
        raise ValueError("Cobertura requiere escenarios históricos P del módulo 1.")
    if source.horizon_days != operation_days:
        raise ValueError("Ejecute el módulo 1 con el mismo horizonte de la operación.")
    return source.run_id
