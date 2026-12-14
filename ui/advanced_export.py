'''Metadatos reproducibles y sensibilidad completa para el reporte avanzado.'''
from __future__ import annotations

import pandas as pd

from trm_core.contracts import DAYS_PER_YEAR
from trm_core.advanced import premium_sensitivity, strike_comparison


VARIABLE_LABELS = {
    "spot": ("Spot S₀", "COP/USD"),
    "strike": ("Strike K", "COP/USD"),
    "sigma": ("Volatilidad σ", "decimal anual"),
    "rd": ("Tasa doméstica rd", "decimal anual continuo"),
    "rf": ("Tasa extranjera rf", "decimal anual continuo"),
    "horizon_days": ("Vencimiento", "días calendario"),
}


def build_sensitivity_export(q_config, q_run_id: str) -> pd.DataFrame:
    '''Exporta los seis análisis OFAT (30 observaciones) bajo la misma valoración Q.'''
    frames = []
    base_values = {
        "spot": q_config.spot,
        "strike": q_config.strike,
        "sigma": q_config.sigma,
        "rd": q_config.rd_continuous,
        "rf": q_config.rf_continuous,
        "horizon_days": q_config.horizon_days,
    }
    for key, (label, unit) in VARIABLE_LABELS.items():
        frame = premium_sensitivity(
            spot=q_config.spot,
            strike=q_config.strike,
            sigma=q_config.sigma,
            rd=q_config.rd_continuous,
            rf=q_config.rf_continuous,
            horizon_days=q_config.horizon_days,
            variable=key,
        )
        frame["Variable"] = label
        frame["Código variable"] = key
        frame["Unidad"] = unit
        frame["Valor base"] = float(base_values[key])
        if key in {"sigma", "rd", "rf"}:
            frame["Valor (%)"] = frame["Valor"] * 100.0
            frame["Valor base (%)"] = float(base_values[key]) * 100.0
        frame["ID valoración Q"] = q_run_id
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def build_advanced_parameters(source, q_result, bundle, forward, risk_table) -> pd.DataFrame:
    '''Construye un inventario de parámetros suficiente para reproducir el análisis.'''
    p = source.config
    q = q_result.config
    buyer = bundle.buyer
    seller = bundle.seller
    buyer_quote = buyer.config.premium_quote
    seller_quote = seller.config.premium_quote
    rows = [
        ("ID simulación P", source.metadata.run_id),
        ("ID valoración Q", q_result.metadata.run_id),
        ("Medida de escenarios de riesgo", source.metadata.measure.value),
        ("Medida de valoración de opciones", q_result.metadata.measure.value),
        ("Par de divisas", "USD/COP"),
        ("Convención de cotización", "COP por USD"),
        ("Spot (COP/USD)", float(q.spot)),
        ("Strike base K (COP/USD)", float(q.strike)),
        ("Volatilidad Q anual (decimal)", float(q.sigma)),
        ("Volatilidad Q anual (%)", float(q.sigma) * 100.0),
        ("Tasa doméstica de entrada (decimal)", float(q.rd_input)),
        ("Tasa doméstica de entrada (%)", float(q.rd_input) * 100.0),
        ("Convención tasa doméstica de entrada", q.rd_convention.value),
        ("Tasa doméstica continua (decimal)", float(q.rd_continuous)),
        ("Tasa doméstica continua (%)", float(q.rd_continuous) * 100.0),
        ("Tasa extranjera de entrada (decimal)", float(q.rf_input)),
        ("Tasa extranjera de entrada (%)", float(q.rf_input) * 100.0),
        ("Convención tasa extranjera de entrada", q.rf_convention.value),
        ("Tasa extranjera continua (decimal)", float(q.rf_continuous)),
        ("Tasa extranjera continua (%)", float(q.rf_continuous) * 100.0),
        ("Convención de tasas del modelo", "Capitalización continua"),
        ("Modelo de valoración de opciones", "Garman-Kohlhagen"),
        ("Modelo de escenarios P", "Movimiento Browniano Geométrico con tendencia histórica"),
        ("Modelo de escenarios Q", "Movimiento Browniano Geométrico neutral al riesgo"),
        ("Base días por año", DAYS_PER_YEAR),
        ("Vencimiento (días)", int(q.horizon_days)),
        ("Tiempo al vencimiento (años)", float(q.horizon_days / DAYS_PER_YEAR)),
        ("Número de escenarios P", int(p.n_scenarios)),
        ("Semilla P", p.seed),
        ("Drift histórico P mu (decimal anual)", float(p.mu)),
        ("Volatilidad histórica P (decimal anual)", float(p.sigma)),
        ("Número de escenarios Q", int(q.n_scenarios)),
        ("Semilla Q", q.seed),
        ("Nominal comprador (USD)", float(buyer.config.notional_usd)),
        ("Nominal vendedor (USD)", float(seller.config.notional_usd)),
        ("Cobertura comprador (fracción)", float(buyer.config.coverage_ratio)),
        ("Cobertura vendedor (fracción)", float(seller.config.coverage_ratio)),
        ("Strike cobertura comprador (COP/USD)", float(buyer.config.strike)),
        ("Strike cobertura vendedor (COP/USD)", float(seller.config.strike)),
        ("Prima Call (COP/USD)", float(buyer_quote.premium_per_usd)),
        ("Prima Put (COP/USD)", float(seller_quote.premium_per_usd)),
        ("Método prima Call", buyer_quote.method.value),
        ("Método prima Put", seller_quote.method.value),
        ("Fuente prima Call", buyer_quote.source),
        ("Fuente prima Put", seller_quote.source),
        ("Medida prima Call", buyer_quote.measure),
        ("Medida prima Put", seller_quote.measure),
        ("ID valoración Q prima Call", buyer_quote.pricing_run_id),
        ("ID valoración Q prima Put", seller_quote.pricing_run_id),
        ("Spot de cotización Call (COP/USD)", buyer_quote.spot),
        ("Strike de cotización Call (COP/USD)", buyer_quote.strike),
        ("Vencimiento cotización Call (días)", buyer_quote.horizon_days),
        ("Tasa doméstica continua cotización Call", buyer_quote.rd_continuous),
        ("Spot de cotización Put (COP/USD)", seller_quote.spot),
        ("Strike de cotización Put (COP/USD)", seller_quote.strike),
        ("Vencimiento cotización Put (días)", seller_quote.horizon_days),
        ("Tasa doméstica continua cotización Put", seller_quote.rd_continuous),
        ("Capitalización prima comprador al vencimiento", bool(buyer.config.capitalize_premium)),
        ("Capitalización prima vendedor al vencimiento", bool(seller.config.capitalize_premium)),
        ("Tipo de opción seleccionado en Q", q.option_type.value),
        ("Paso temporal diario P/Q", "1/365"),
        ("Prima Call capitalizada (COP/USD)", float(buyer.premium_per_usd_at_maturity)),
        ("Prima Put capitalizada (COP/USD)", float(seller.premium_per_usd_at_maturity)),
        ("Forward teórico (COP/USD)", float(forward.forward_rate)),
        ("Convención Forward", "F0 = S0 × exp((rd − rf) × T)"),
        ("Basis, spreads y colateral Forward", "No incluidos"),
        ("Niveles de confianza VaR/CVaR", "95 % y 99 %"),
        ("Definición pérdida comprador", "Costo total − nominal × spot inicial"),
        ("Definición pérdida vendedor", "Nominal × spot inicial − ingreso total"),
        ("Método VaR", "Cuantil empírico con interpolación lineal"),
        ("Método CVaR", "Media de las peores ceil((1−confianza)×N) pérdidas"),
        ("Número de estrategias en tabla de riesgo", int(risk_table.shape[0])),
        ("ID de escenarios P en cobertura", buyer.source_run_id),
        ("Horizonte de escenarios P (días)", int(source.config.horizon_days)),
    ]
    return pd.DataFrame(rows, columns=["Parámetro", "Valor"])


def build_strike_comparison_export(
    terminal_trm,
    *,
    spot: float,
    sigma: float,
    rd: float,
    rf: float,
    horizon_days: int,
    notional_usd: float,
    coverage_ratio: float,
    strikes,
    source_run_id: str,
    valuation_run_id: str,
    confidence: float = 0.95,
    capitalize_premium: bool = True,
) -> pd.DataFrame:
    """Exporta ambas estrategias (Call comprador y Put vendedor) sobre los mismos P."""
    frames = []
    for operation, option_label in (("buyer", "Call"), ("seller", "Put")):
        frame = strike_comparison(
            terminal_trm,
            spot=spot,
            sigma=sigma,
            rd=rd,
            rf=rf,
            horizon_days=horizon_days,
            notional_usd=notional_usd,
            coverage_ratio=coverage_ratio,
            operation=operation,
            strikes=strikes,
            source_run_id=source_run_id, confidence=confidence,
            capitalize_premium=capitalize_premium,
        )
        frame.insert(1, "Opción", option_label)
        frame["ID valoración Q"] = valuation_run_id
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    expected = {"Comprador", "Vendedor"}
    if set(combined["Operación"]) != expected:
        raise RuntimeError("La exportación de strikes no contiene ambas operaciones.")
    if combined["ID escenarios P"].nunique() != 1 or combined["ID valoración Q"].nunique() != 1:
        raise RuntimeError("La comparación de strikes mezcla identificadores P/Q.")
    return combined
