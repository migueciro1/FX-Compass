"""Informes, gráficos y exportaciones locales del módulo 2."""
from dataclasses import asdict
from pathlib import Path
import csv
import json

import numpy as np
import plotly.graph_objects as go

from .options import OptionType, value_options, save_option_result


def payoff_histogram_figure(result, option_type: OptionType | str):
    option_type = OptionType(option_type)
    payoff = result.payoffs(option_type)
    fig = go.Figure(go.Histogram(x=payoff, nbinsx=45, marker_color="#36769E",
                                 name=f"Payoff {option_type.value.upper()}",
                                 hovertemplate="Payoff: %{x:,.2f} COP/USD<br>Frecuencia: %{y}<extra></extra>"))
    fig.add_vline(x=float(np.mean(payoff)), line_dash="dash", line_color="#0F766E",
                  annotation_text=f"Promedio: {np.mean(payoff):,.2f}")
    fig.update_layout(template="plotly_white", title=f"Histograma de payoffs {option_type.value.upper()} · {len(payoff):,} escenarios Q",
                      xaxis_title="Payoff al vencimiento (COP/USD)", yaxis_title="Frecuencia", height=450,
                      bargap=0.04)
    return fig


def price_comparison_figure(valuation):
    labels = ["Call", "Put"]
    mc = [valuation.call.mc_price, valuation.put.mc_price]
    bsm = [valuation.call.bsm_price, valuation.put.bsm_price]
    fig = go.Figure()
    fig.add_bar(name="Monte Carlo", x=labels, y=mc, marker_color="#36769E")
    fig.add_bar(name="Garman-Kohlhagen", x=labels, y=bsm, marker_color="#0F766E")
    fig.update_layout(template="plotly_white", barmode="group", title="Comparación de primas por metodología",
                      xaxis_title="Tipo de opción", yaxis_title="Prima (COP por USD de nominal)", height=450)
    return fig


def export_option_report(result, directory):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    valuation = value_options(result)
    c = result.config
    discount = c.discount_domestic
    with (out / "escenarios_opciones.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["escenario_id", "trm_terminal_cop_usd", "payoff_call_cop_usd",
                    "payoff_put_cop_usd", "payoff_call_descontado_cop_usd",
                    "payoff_put_descontado_cop_usd"])
        for i, (st, call, put) in enumerate(zip(result.terminal, result.call_payoffs, result.put_payoffs), 1):
            w.writerow([i, st, call, put, call * discount, put * discount])
    with (out / "comparacion_primas.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["opcion", "prima_monte_carlo", "prima_garman_kohlhagen",
                    "diferencia_absoluta", "diferencia_porcentual_vs_bsm",
                    "error_estandar_mc", "ic95_inferior_mc", "ic95_superior_mc",
                    "bsm_dentro_ic95_mc"])
        for m in (valuation.call, valuation.put):
            w.writerow([m.option_type.value, m.mc_price, m.bsm_price, m.absolute_difference,
                        "" if m.percentage_difference is None else m.percentage_difference,
                        m.standard_error, m.ci95_low, m.ci95_high, m.bsm_inside_mc_ci95])
    with (out / "trayectorias_neutral_riesgo.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["escenario_id"] + [f"dia_{d}" for d in range(c.horizon_days + 1)])
        for i, row in enumerate(result.paths, 1):
            w.writerow([i, *row])
    save_option_result(result, out / "simulacion_neutral_riesgo.npz")

    def metric_dict(m):
        return {
            "tipo": m.option_type.value,
            "prima_monte_carlo": m.mc_price,
            "prima_garman_kohlhagen": m.bsm_price,
            "diferencia_absoluta": m.absolute_difference,
            "diferencia_porcentual_vs_bsm": m.percentage_difference,
            "error_estandar_monte_carlo": m.standard_error,
            "ic95_monte_carlo": [m.ci95_low, m.ci95_high],
            "bsm_dentro_ic95_mc": m.bsm_inside_mc_ci95,
            "payoff_promedio_no_descontado": m.payoff_mean,
            "desviacion_payoff_no_descontado": m.payoff_std,
            "d1": m.d1, "d2": m.d2,
        }

    config = {
        "spot": c.spot, "strike": c.strike, "sigma": c.sigma,
        "rd_input": c.rd_input, "rf_input": c.rf_input,
        "rd_convention": c.rd_convention.value, "rf_convention": c.rf_convention.value,
        "rd_continuous": c.rd_continuous, "rf_continuous": c.rf_continuous,
        "horizon_days": c.horizon_days, "maturity_years": c.maturity,
        "n_scenarios": c.n_scenarios, "seed": c.seed,
        "option_type_selected": c.option_type.value,
        "measure": "Q", "days_per_year": 365,
        "risk_neutral_drift": c.rd_continuous - c.rf_continuous,
        "discount_factor_domestic": discount,
    }
    summary = {
        "config": config,
        "metadata": {"run_id": result.metadata.run_id, "measure": result.metadata.measure.value},
        "call": metric_dict(valuation.call),
        "put": metric_dict(valuation.put),
        "selected": metric_dict(valuation.selected),
        "paridad_call_put": {
            "residuo_bsm": valuation.call_put_parity_bsm_residual,
            "residuo_mc_vs_forward_muestral": valuation.call_put_parity_mc_residual_vs_sample_forward,
            "paridad_teorica": c.spot * np.exp(-c.rf_continuous * c.maturity)
                                - c.strike * np.exp(-c.rd_continuous * c.maturity),
        },
        "payoff_percentiles": {
            "call": {f"p{p}": float(np.percentile(result.call_payoffs, p)) for p in (5, 25, 50, 75, 95)},
            "put": {f"p{p}": float(np.percentile(result.put_payoffs, p)) for p in (5, 25, 50, 75, 95)},
        },
        "metodologia": "Monte Carlo Q diario; payoff descontado a rd; BSM divisas Garman-Kohlhagen.",
    }
    (out / "resumen_opciones.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    call_fig = payoff_histogram_figure(result, OptionType.CALL)
    put_fig = payoff_histogram_figure(result, OptionType.PUT)
    comparison_fig = price_comparison_figure(valuation)
    # Plotly se incrusta localmente: el HTML no depende de CDN.
    html = "<!doctype html><html lang='es'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>TRM · Valoración de opciones</title><style>body{font:16px system-ui;margin:32px auto;max-width:1100px;padding:0 20px;color:#19334b}table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid #dce5ec;text-align:right}td:first-child,th:first-child{text-align:left}small{color:#52677b}</style></head><body>"
    html += f"<h1>Valoración de opciones sobre TRM</h1><p>Medida Q · {c.horizon_days} días · {c.n_scenarios:,} escenarios · Semilla {c.seed}</p>"
    html += f"<p>Spot {c.spot:,.2f} · Strike {c.strike:,.2f} COP/USD · σ {c.sigma:.4%} · rd continuo {c.rd_continuous:.6%} · rf continuo {c.rf_continuous:.6%}</p>"
    html += comparison_fig.to_html(full_html=False, include_plotlyjs=True, config={"displaylogo": False, "responsive": True})
    html += call_fig.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False, "responsive": True})
    html += put_fig.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False, "responsive": True})
    html += "<h2>Comparación de primas</h2><table><tr><th>Opción</th><th>Monte Carlo</th><th>Garman-Kohlhagen</th><th>Diferencia abs.</th><th>Diferencia % vs BSM</th><th>IC95 MC</th></tr>"
    for m in (valuation.call, valuation.put):
        pct = "No definida (BSM≈0)" if m.percentage_difference is None else f"{m.percentage_difference:.4f}%"
        html += f"<tr><td>{m.option_type.value.upper()}</td><td>{m.mc_price:,.4f}</td><td>{m.bsm_price:,.4f}</td><td>{m.absolute_difference:,.4f}</td><td>{pct}</td><td>[{m.ci95_low:,.4f}; {m.ci95_high:,.4f}]</td></tr>"
    html += "</table><p><small>Las primas se expresan en COP por USD de nominal. El histograma representa payoffs no descontados al vencimiento; la prima Monte Carlo es el promedio de payoffs descontados a la tasa doméstica. El resultado depende de los parámetros y supuestos del modelo.</small></p></body></html>"
    (out / "graficos_opciones.html").write_text(html, encoding="utf-8")
    return summary
