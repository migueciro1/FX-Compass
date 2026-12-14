"""Exportaciones en memoria para descarga desde la aplicación local."""
from __future__ import annotations

from io import BytesIO
import json
import zipfile

import numpy as np
import pandas as pd

from trm_core.simulation import statistics as simulation_statistics, theoretical, mean_validation
from trm_core.options import OptionSimulationResult, OptionValuation
from trm_core.hedging import summarize_coverage, extreme_scenario_table
from .workflows import CoverageBundle


def _excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
    return buffer.getvalue()


def simulation_frames(result):
    c = result.config
    paths = pd.DataFrame(result.paths, columns=[f"dia_{i}" for i in range(c.horizon_days + 1)])
    paths.insert(0, "escenario_id", np.arange(1, c.n_scenarios + 1))
    terminal = pd.DataFrame({"escenario_id": np.arange(1, c.n_scenarios + 1),
                             "trm_terminal_cop_usd": result.terminal})
    stats = simulation_statistics(result)
    theory = theoretical(c)
    summary = pd.DataFrame([
        {"indicador": k, "monte_carlo": v, "teorico": theory.get(k),
         "diferencia": None if k not in theory else v - theory[k]}
        for k, v in stats.items()
    ])
    return paths, terminal, summary


def simulation_metadata(result) -> pd.DataFrame:
    c, m = result.config, result.metadata
    return pd.DataFrame([
        {"campo": "medida", "valor": m.measure.value},
        {"campo": "run_id", "valor": m.run_id},
        {"campo": "spot_cop_usd", "valor": c.spot},
        {"campo": "mu_anual", "valor": c.mu},
        {"campo": "sigma_anual", "valor": c.sigma},
        {"campo": "horizon_days", "valor": c.horizon_days},
        {"campo": "n_scenarios", "valor": c.n_scenarios},
        {"campo": "seed", "valor": c.seed},
        {"campo": "dt", "valor": "1/365"},
    ])


def simulation_excel(result) -> bytes:
    paths, terminal, summary = simulation_frames(result)
    return _excel_bytes({"Parametros_P": simulation_metadata(result), "Trayectorias": paths,
                         "Terminales": terminal, "Estadisticos": summary})


def simulation_csv(result) -> bytes:
    _, terminal, _ = simulation_frames(result)
    return terminal.to_csv(index=False).encode("utf-8-sig")


def option_frames(result: OptionSimulationResult, valuation: OptionValuation):
    paths = pd.DataFrame(result.paths, columns=[f"dia_{i}" for i in range(result.config.horizon_days + 1)])
    paths.insert(0, "escenario_id", np.arange(1, result.config.n_scenarios + 1))
    terminal = pd.DataFrame({
        "escenario_id": np.arange(1, result.config.n_scenarios + 1),
        "trm_terminal_Q_cop_usd": result.terminal,
        "payoff_call_cop_usd": result.call_payoffs,
        "payoff_put_cop_usd": result.put_payoffs,
        "payoff_call_desc_cop_usd": result.call_payoffs * result.config.discount_domestic,
        "payoff_put_desc_cop_usd": result.put_payoffs * result.config.discount_domestic,
    })
    metrics = pd.DataFrame([
        {"opcion": m.option_type.value.upper(), "prima_monte_carlo": m.mc_price,
         "prima_garman_kohlhagen": m.bsm_price, "diferencia_absoluta": m.absolute_difference,
         "diferencia_porcentual": m.percentage_difference, "error_estandar": m.standard_error,
         "ic95_inferior": m.ci95_low, "ic95_superior": m.ci95_high,
         "BSM_dentro_IC95": m.bsm_inside_mc_ci95}
        for m in (valuation.call, valuation.put)
    ])
    return paths, terminal, metrics


def option_metadata(result: OptionSimulationResult) -> pd.DataFrame:
    c, m = result.config, result.metadata
    return pd.DataFrame([
        {"campo": "medida", "valor": m.measure.value},
        {"campo": "run_id", "valor": m.run_id},
        {"campo": "spot_cop_usd", "valor": c.spot},
        {"campo": "strike_cop_usd", "valor": c.strike},
        {"campo": "sigma_anual", "valor": c.sigma},
        {"campo": "rd_input", "valor": c.rd_input},
        {"campo": "rd_convention", "valor": c.rd_convention.value},
        {"campo": "rd_continuous", "valor": c.rd_continuous},
        {"campo": "rf_input", "valor": c.rf_input},
        {"campo": "rf_convention", "valor": c.rf_convention.value},
        {"campo": "rf_continuous", "valor": c.rf_continuous},
        {"campo": "horizon_days", "valor": c.horizon_days},
        {"campo": "n_scenarios", "valor": c.n_scenarios},
        {"campo": "seed", "valor": c.seed},
        {"campo": "option_type_selected", "valor": c.option_type.value},
    ])


def option_excel(result: OptionSimulationResult, valuation: OptionValuation) -> bytes:
    paths, terminal, metrics = option_frames(result, valuation)
    return _excel_bytes({"Parametros_Q": option_metadata(result), "Trayectorias_Q": paths,
                         "Escenarios_Q": terminal, "Comparacion_primas": metrics})


def coverage_frames(bundle: CoverageBundle):
    b, s = bundle.buyer, bundle.seller
    scenarios = pd.DataFrame({
        "escenario_id": np.arange(1, b.source_n_scenarios + 1),
        "trm_terminal_cop_usd": b.terminal_trm,
        "comprador_costo_sin_cobertura_cop": b.result_unhedged_cop,
        "comprador_costo_con_call_cop": b.result_hedged_cop,
        "comprador_beneficio_neto_cop": b.net_benefit_cop,
        "comprador_tasa_efectiva_con_call": b.effective_rate_hedged,
        "vendedor_ingreso_sin_cobertura_cop": s.result_unhedged_cop,
        "vendedor_ingreso_con_put_cop": s.result_hedged_cop,
        "vendedor_beneficio_neto_cop": s.net_benefit_cop,
        "vendedor_tasa_efectiva_con_put": s.effective_rate_hedged,
    })
    extreme_rows = []
    for r in (b, s):
        for row in extreme_scenario_table(r):
            extreme_rows.append({"operacion": r.config.operation.value, **row})
    extremes = pd.DataFrame(extreme_rows)
    summaries = []
    for r in (b, s):
        for strategy, key in (("Sin cobertura", "unhedged"), ("Con cobertura", "hedged"), ("Beneficio neto", "net_benefit")):
            stat = summarize_coverage(r)[key]
            summaries.append({"operacion": r.config.operation.value, "estrategia": strategy, **stat})
    summary = pd.DataFrame(summaries)
    ratios = []
    for op, results in (("Comprador", bundle.buyer_ratio_results), ("Vendedor", bundle.seller_ratio_results)):
        for r in results:
            sm = summarize_coverage(r)
            ratios.append({"operacion": op, "cobertura_pct": r.config.coverage_ratio * 100,
                           "desviacion_resultado_cop": sm["hedged"]["std"],
                           "resultado_medio_cop": sm["hedged"]["mean"],
                           "beneficio_medio_cop": sm["net_benefit"]["mean"],
                           "prob_beneficio_positivo_pct": sm["probability_positive_net_benefit_pct"],
                           "run_id_P": r.source_run_id})
    ratios_frame = pd.DataFrame(ratios)
    return scenarios, extremes, summary, ratios_frame


def coverage_excel(bundle: CoverageBundle) -> bytes:
    scenarios, extremes, summary, ratios = coverage_frames(bundle)
    params = pd.DataFrame([
        {"parametro": "ID simulación P", "valor": bundle.buyer.source_run_id},
        {"parametro": "Medida de escenarios", "valor": "P"},
        {"parametro": "Número de escenarios", "valor": bundle.buyer.source_n_scenarios},
        {"parametro": "Horizonte días", "valor": bundle.buyer.horizon_days},
        {"parametro": "Spot COP/USD", "valor": bundle.buyer.spot},
        {"parametro": "Nominal USD", "valor": bundle.buyer.config.notional_usd},
        {"parametro": "Strike COP/USD", "valor": bundle.buyer.config.strike},
        {"parametro": "Cobertura comprador", "valor": bundle.buyer.config.coverage_ratio},
        {"parametro": "Prima Call COP/USD", "valor": bundle.buyer.config.premium_quote.premium_per_usd},
        {"parametro": "Método prima Call", "valor": bundle.buyer.config.premium_quote.method.value},
        {"parametro": "Prima Put COP/USD", "valor": bundle.seller.config.premium_quote.premium_per_usd},
        {"parametro": "Método prima Put", "valor": bundle.seller.config.premium_quote.method.value},
        {"parametro": "Capitalización prima", "valor": bundle.buyer.config.capitalize_premium},
        {"parametro": "ID valoración Q prima Call", "valor": bundle.buyer.config.premium_quote.pricing_run_id or "No aplica (prima manual)"},
        {"parametro": "ID valoración Q prima Put", "valor": bundle.seller.config.premium_quote.pricing_run_id or "No aplica (prima manual)"},
        {"parametro": "Medida prima Call", "valor": bundle.buyer.config.premium_quote.measure},
        {"parametro": "Medida prima Put", "valor": bundle.seller.config.premium_quote.measure},
        {"parametro": "Fuente prima Call", "valor": bundle.buyer.config.premium_quote.source},
        {"parametro": "Fuente prima Put", "valor": bundle.seller.config.premium_quote.source},
        {"parametro": "Spot de la cotización Call", "valor": bundle.buyer.config.premium_quote.spot},
        {"parametro": "Strike de la cotización Call", "valor": bundle.buyer.config.premium_quote.strike},
        {"parametro": "Vencimiento de la cotización Call (días)", "valor": bundle.buyer.config.premium_quote.horizon_days},
        {"parametro": "Tasa doméstica continua de la cotización Call", "valor": bundle.buyer.config.premium_quote.rd_continuous},
        {"parametro": "Spot de la cotización Put", "valor": bundle.seller.config.premium_quote.spot},
        {"parametro": "Strike de la cotización Put", "valor": bundle.seller.config.premium_quote.strike},
        {"parametro": "Vencimiento de la cotización Put (días)", "valor": bundle.seller.config.premium_quote.horizon_days},
        {"parametro": "Tasa doméstica continua de la cotización Put", "valor": bundle.seller.config.premium_quote.rd_continuous},
    ])
    return _excel_bytes({"Escenarios": scenarios, "Escenarios_extremos": extremes,
                         "Resumen": summary, "Porcentajes": ratios, "Parametros": params})


def coverage_csv(bundle: CoverageBundle) -> bytes:
    scenarios, _, _, _ = coverage_frames(bundle)
    return scenarios.to_csv(index=False).encode("utf-8-sig")


def results_zip(*, simulation=None, option_result=None, valuation=None, coverage=None) -> bytes:
    """Crea un paquete con las exportaciones de los módulos ya ejecutados."""
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if simulation is not None:
            paths, terminal, stats = simulation_frames(simulation)
            zf.writestr("modulo1/trayectorias.csv", paths.to_csv(index=False).encode("utf-8-sig"))
            zf.writestr("modulo1/escenarios_terminales.csv", terminal.to_csv(index=False).encode("utf-8-sig"))
            zf.writestr("modulo1/estadisticos.csv", stats.to_csv(index=False).encode("utf-8-sig"))
            zf.writestr("modulo1/parametros.json", simulation_metadata(simulation).to_json(orient="records", force_ascii=False, indent=2).encode("utf-8"))
        if option_result is not None and valuation is not None:
            paths, terminal, metrics = option_frames(option_result, valuation)
            zf.writestr("modulo2/trayectorias_Q.csv", paths.to_csv(index=False).encode("utf-8-sig"))
            zf.writestr("modulo2/escenarios_Q.csv", terminal.to_csv(index=False).encode("utf-8-sig"))
            zf.writestr("modulo2/comparacion_primas.csv", metrics.to_csv(index=False).encode("utf-8-sig"))
            zf.writestr("modulo2/parametros.json", option_metadata(option_result).to_json(orient="records", force_ascii=False, indent=2).encode("utf-8"))
        if coverage is not None:
            scenarios, extremes, summary, ratios = coverage_frames(coverage)
            zf.writestr("modulo3/escenarios_cobertura.csv", scenarios.to_csv(index=False).encode("utf-8-sig"))
            zf.writestr("modulo3/escenarios_extremos.csv", extremes.to_csv(index=False).encode("utf-8-sig"))
            zf.writestr("modulo3/resumen.csv", summary.to_csv(index=False).encode("utf-8-sig"))
            zf.writestr("modulo3/porcentajes_cobertura.csv", ratios.to_csv(index=False).encode("utf-8-sig"))
            zf.writestr("modulo3/parametros.json", pd.DataFrame([
                {"operacion": "comprador", "run_id_P": coverage.buyer.source_run_id,
                 "nominal_usd": coverage.buyer.config.notional_usd,
                 "strike": coverage.buyer.config.strike,
                 "cobertura": coverage.buyer.config.coverage_ratio,
                 "prima_cop_usd": coverage.buyer.config.premium_quote.premium_per_usd,
                 "metodo_prima": coverage.buyer.config.premium_quote.method.value,
                 "medida_prima": coverage.buyer.config.premium_quote.measure,
                 "run_id_Q_prima": coverage.buyer.config.premium_quote.pricing_run_id},
                {"operacion": "vendedor", "run_id_P": coverage.seller.source_run_id,
                 "nominal_usd": coverage.seller.config.notional_usd,
                 "strike": coverage.seller.config.strike,
                 "cobertura": coverage.seller.config.coverage_ratio,
                 "prima_cop_usd": coverage.seller.config.premium_quote.premium_per_usd,
                 "metodo_prima": coverage.seller.config.premium_quote.method.value,
                 "medida_prima": coverage.seller.config.premium_quote.measure,
                 "run_id_Q_prima": coverage.seller.config.premium_quote.pricing_run_id},
            ]).to_json(orient="records", force_ascii=False, indent=2).encode("utf-8"))
    return buffer.getvalue()


def advanced_excel(*, forward_scenarios: pd.DataFrame, risk_table: pd.DataFrame,
                   sensitivity: pd.DataFrame, greeks: pd.DataFrame,
                   strikes: pd.DataFrame, parameters: pd.DataFrame) -> bytes:
    """Exporta las funcionalidades adicionales de la etapa 7."""
    return _excel_bytes({
        "Forward_escenarios": forward_scenarios,
        "VaR_CVaR": risk_table,
        "Sensibilidad_primas": sensitivity,
        "Griegas": greeks,
        "Comparacion_strikes": strikes,
        "Parametros": parameters,
    })
