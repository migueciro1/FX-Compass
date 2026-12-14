"""Informes, tablas y exportaciones locales del módulo 3."""
from __future__ import annotations

from pathlib import Path
import csv
import json

import numpy as np
import plotly.graph_objects as go

from .hedging import (
    CoverageResult, OperationType, summarize_coverage, extreme_scenario_table
)


def coverage_comparison_figure(result: CoverageResult):
    """Resultado de la operación en función de la TRM terminal."""
    c = result.config
    lo = max(0.01, float(np.min(result.terminal_trm)))
    hi = float(np.max(result.terminal_trm))
    x = np.linspace(lo, hi, 300)
    n, h, k = c.notional_usd, c.coverage_ratio, c.strike
    premium = result.premium_per_usd_at_maturity * n * h
    unhedged = n * x
    if c.operation is OperationType.BUYER:
        hedged = unhedged - n * h * np.maximum(x - k, 0.0) + premium
        title = "Importador · costo total con y sin cobertura Call"
        ytitle = "Costo total de la operación (COP)"
        name0, name1 = "Costo sin cobertura", "Costo con Call"
    else:
        hedged = unhedged + n * h * np.maximum(k - x, 0.0) - premium
        title = "Exportador · ingreso total con y sin cobertura Put"
        ytitle = "Ingreso total de la operación (COP)"
        name0, name1 = "Ingreso sin cobertura", "Ingreso con Put"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=unhedged, mode="lines", name=name0,
        line=dict(color="#64748B", dash="dash", width=2),
        hovertemplate="TRM: %{x:,.2f} COP/USD<br>Resultado: %{y:,.0f} COP<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=hedged, mode="lines", name=name1,
        line=dict(color="#0F766E", width=3),
        hovertemplate="TRM: %{x:,.2f} COP/USD<br>Resultado: %{y:,.0f} COP<extra></extra>",
    ))
    fig.add_vline(x=k, line_dash="dot", line_color="#B45309",
                  annotation_text=f"Strike: {k:,.2f}")
    fig.update_layout(
        template="plotly_white", title=title,
        xaxis_title="TRM al vencimiento (COP/USD)", yaxis_title=ytitle,
        height=520, hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def outcome_percentile_figure(buyer: CoverageResult, seller: CoverageResult):
    p = [5, 25, 50, 75, 95]
    fig = go.Figure()
    fig.add_bar(name="Importador · sin Call", x=[f"P{x}" for x in p],
                y=[np.percentile(buyer.result_unhedged_cop, x) for x in p],
                marker_color="#94A3B8")
    fig.add_bar(name="Importador · con Call", x=[f"P{x}" for x in p],
                y=[np.percentile(buyer.result_hedged_cop, x) for x in p],
                marker_color="#2563EB")
    fig.add_bar(name="Exportador · sin Put", x=[f"P{x}" for x in p],
                y=[np.percentile(seller.result_unhedged_cop, x) for x in p],
                marker_color="#CBD5E1")
    fig.add_bar(name="Exportador · con Put", x=[f"P{x}" for x in p],
                y=[np.percentile(seller.result_hedged_cop, x) for x in p],
                marker_color="#0F766E")
    fig.update_layout(
        template="plotly_white", barmode="group",
        title="Percentiles de costos e ingresos por estrategia",
        xaxis_title="Percentil de la distribución del resultado",
        yaxis_title="COP", height=520,
    )
    return fig


def _write_csv(path: Path, headers, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def export_coverage_report(
    buyer: CoverageResult,
    seller: CoverageResult,
    buyer_ratio_results,
    seller_ratio_results,
    directory: str | Path,
):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    if buyer.source_run_id != seller.source_run_id:
        raise ValueError("Comprador y vendedor deben reutilizar la misma corrida P.")
    if not np.array_equal(buyer.terminal_trm, seller.terminal_trm):
        raise ValueError("Comprador y vendedor deben utilizar los mismos precios terminales.")
    if buyer.horizon_days != seller.horizon_days or buyer.source_n_scenarios != seller.source_n_scenarios:
        raise ValueError("Horizontes o cantidades de escenarios incompatibles.")

    # Exportación por escenario, con ambos tipos de operación en una sola tabla.
    scenario_rows = []
    for i in range(buyer.source_n_scenarios):
        scenario_rows.append([
            i + 1, buyer.terminal_trm[i],
            buyer.result_unhedged_cop[i], buyer.result_hedged_cop[i],
            buyer.net_benefit_cop[i], buyer.effective_rate_unhedged[i],
            buyer.effective_rate_hedged[i],
            seller.result_unhedged_cop[i], seller.result_hedged_cop[i],
            seller.net_benefit_cop[i], seller.effective_rate_unhedged[i],
            seller.effective_rate_hedged[i],
        ])
    _write_csv(
        out / "escenarios_cobertura.csv",
        ["escenario_id", "trm_terminal_cop_usd",
         "comprador_costo_sin_cobertura_cop", "comprador_costo_con_call_cop",
         "comprador_beneficio_neto_cop", "comprador_tasa_sin_cobertura",
         "comprador_tasa_efectiva_con_call",
         "vendedor_ingreso_sin_cobertura_cop", "vendedor_ingreso_con_put_cop",
         "vendedor_beneficio_neto_cop", "vendedor_tasa_sin_cobertura",
         "vendedor_tasa_efectiva_con_put"],
        scenario_rows,
    )

    # Tabla extrema pedida por el profesor: percentiles de TRM, no percentiles
    # independientes del vector de resultados.
    extreme_rows = []
    for result in (buyer, seller):
        for row in extreme_scenario_table(result):
            extreme_rows.append([
                result.config.operation.value, row["percentile_trm"],
                row["trm_terminal_cop_usd"], row["result_unhedged_cop"],
                row["result_hedged_cop"], row["net_benefit_cop"],
                row["effective_rate_unhedged"], row["effective_rate_hedged"],
            ])
    _write_csv(
        out / "escenarios_extremos.csv",
        ["operacion", "percentil_trm", "trm_terminal_cop_usd",
         "resultado_sin_cobertura_cop", "resultado_con_cobertura_cop",
         "beneficio_neto_cobertura_cop", "tasa_efectiva_sin_cobertura",
         "tasa_efectiva_con_cobertura"],
        extreme_rows,
    )

    # Estadísticos de los resultados y tasas efectivas.
    summary = {
        "source": {
            "run_id": buyer.source_run_id,
            "measure": "P",
            "seed": buyer.source_seed,
            "n_scenarios": buyer.source_n_scenarios,
            "horizon_days": buyer.horizon_days,
            "spot": buyer.spot,
        },
        "buyer": summarize_coverage(buyer),
        "seller": summarize_coverage(seller),
        "extreme_scenarios": {
            "buyer": extreme_scenario_table(buyer),
            "seller": extreme_scenario_table(seller),
        },
        "methodology": {
            "buyer": "Costo = M*ST - h*M*max(ST-K,0) + prima equivalente al vencimiento.",
            "seller": "Ingreso = M*ST + h*M*max(K-ST,0) - prima equivalente al vencimiento.",
            "net_benefit": "Comprador: costo sin cobertura menos costo con cobertura. Vendedor: ingreso con cobertura menos ingreso sin cobertura.",
            "effective_rate": "Resultado total COP / monto total USD.",
            "premium_timing": "Prima pagada al inicio; por defecto se capitaliza a vencimiento con la tasa doméstica continua de la cotización.",
            "scenario_source": "Exclusivamente los escenarios históricos P del módulo 1; no se usan escenarios Q.",
        },
    }
    (out / "resumen_cobertura.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    rows = []
    for result in (buyer, seller):
        stats = summarize_coverage(result)
        for strategy_key in ("unhedged", "hedged", "net_benefit", "effective_rate_unhedged", "effective_rate_hedged"):
            st = stats[strategy_key]
            rows.append([
                result.config.operation.value, strategy_key, result.config.notional_usd,
                result.config.coverage_ratio, result.config.strike,
                stats["premium_per_usd_initial"], stats["premium_per_usd_at_maturity"],
                *[st[k] for k in ("mean", "median", "std", "min", "max", "p5", "p25", "p50", "p75", "p95")],
            ])
    _write_csv(
        out / "resumen_estadistico.csv",
        ["operacion", "serie", "nominal_usd", "porcentaje_cobertura", "strike",
         "prima_inicial_cop_usd", "prima_equivalente_vencimiento_cop_usd",
         "media", "mediana", "desviacion_estandar", "minimo", "maximo",
         "p5", "p25", "p50", "p75", "p95"],
        rows,
    )

    # Funcionalidad opcional O02: porcentajes 0, 25, 50, 75 y 100 %.
    ratio_rows = []
    for results in (buyer_ratio_results, seller_ratio_results):
        for result in results:
            st = summarize_coverage(result)
            ratio_rows.append([
                result.config.operation.value, result.config.coverage_ratio * 100,
                st["unhedged"]["mean"], st["hedged"]["mean"],
                st["unhedged"]["std"], st["hedged"]["std"],
                st["net_benefit"]["mean"],
                st["probability_positive_net_benefit_pct"],
                st["effective_rate_hedged"]["mean"],
                st["effective_rate_hedged"]["std"],
            ])
    _write_csv(
        out / "comparacion_porcentaje_cobertura.csv",
        ["operacion", "cobertura_pct", "resultado_medio_sin_cobertura_cop",
         "resultado_medio_con_cobertura_cop", "desv_estandar_sin_cobertura_cop",
         "desv_estandar_con_cobertura_cop", "beneficio_neto_medio_cop",
         "probabilidad_beneficio_neto_positivo_pct",
         "tasa_efectiva_media_con_cobertura", "desv_estandar_tasa_efectiva_con_cobertura"],
        ratio_rows,
    )

    buyer_fig = coverage_comparison_figure(buyer)
    seller_fig = coverage_comparison_figure(seller)
    pct_fig = outcome_percentile_figure(buyer, seller)
    html = (
        "<!doctype html><html lang='es'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>TRM · Cobertura cambiaria</title>"
        "<style>body{font:16px system-ui;margin:28px auto;max-width:1150px;padding:0 20px;color:#19334b}"
        "table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px;border-bottom:1px solid #dce5ec;text-align:right}"
        "td:first-child,th:first-child{text-align:left}.note{color:#52677b}</style></head><body>"
        "<h1>Evaluación de estrategias de cobertura cambiaria</h1>"
        f"<p>Escenarios históricos P · {buyer.source_n_scenarios:,} escenarios · "
        f"{buyer.horizon_days} días · ID {buyer.source_run_id}</p>"
        "<p class='note'>La cobertura reutiliza exactamente los precios terminales del módulo 1. "
        "Las primas proceden del módulo 2; revisar tasas y cotización antes de usarlas como precio de mercado.</p>"
    )
    html += buyer_fig.to_html(full_html=False, include_plotlyjs=True, config={"displaylogo": False, "responsive": True})
    html += seller_fig.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False, "responsive": True})
    html += pct_fig.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False, "responsive": True})
    html += "<h2>Percentiles de la TRM y resultados en escenarios extremos</h2>"
    html += "<p>Beneficio neto positivo significa ahorro para el comprador o ingreso adicional para el vendedor.</p>"
    html += "<table><tr><th>Operación</th><th>Percentil TRM</th><th>TRM</th><th>Sin cobertura (COP)</th><th>Con cobertura (COP)</th><th>Beneficio neto (COP)</th></tr>"
    for result in (buyer, seller):
        for row in extreme_scenario_table(result):
            html += (
                f"<tr><td>{result.config.operation.value}</td><td>P{row['percentile_trm']}</td>"
                f"<td>{row['trm_terminal_cop_usd']:,.2f}</td>"
                f"<td>{row['result_unhedged_cop']:,.0f}</td>"
                f"<td>{row['result_hedged_cop']:,.0f}</td>"
                f"<td>{row['net_benefit_cop']:,.0f}</td></tr>"
            )
    html += "</table><h2>Supuestos</h2><ul>"
    html += "<li>Opciones europeas Call para compradores y Put para vendedores.</li>"
    html += "<li>La prima se aplica solo al nominal cubierto.</li>"
    html += "<li>La prima inicial se capitaliza a vencimiento con rd continuo, salvo configuración contraria.</li>"
    html += "<li>Los escenarios son históricos P; no son escenarios neutrales Q.</li>"
    html += "</ul></body></html>"
    (out / "informe_cobertura.html").write_text(html, encoding="utf-8")
    export_coverage_workbook(out)
    return summary


def export_coverage_workbook(directory: str | Path):
    """Construye un libro Excel con escenarios, estadísticas y escenarios extremos."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    import pandas as pd

    out = Path(directory)
    specs = [
        ("Escenarios", "escenarios_cobertura.csv"),
        ("Resumen", "resumen_estadistico.csv"),
        ("Extremos", "escenarios_extremos.csv"),
        ("Cobertura %", "comparacion_porcentaje_cobertura.csv"),
    ]
    wb = Workbook()
    default = wb.active
    wb.remove(default)
    for sheet_name, filename in specs:
        df = pd.read_csv(out / filename, encoding="utf-8-sig")
        ws = wb.create_sheet(sheet_name)
        ws.append(list(df.columns))
        for row in df.itertuples(index=False, name=None):
            ws.append([None if pd.isna(v) else v for v in row])
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="183B56")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.row_dimensions[1].height = 32
        for col_idx, column_cells in enumerate(ws.columns, 1):
            sample = list(column_cells)[: min(ws.max_row, 100)]
            width = min(34, max(12, max(len(str(c.value or "")) for c in sample) + 2))
            ws.column_dimensions[get_column_letter(col_idx)].width = width
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value, (int, float)):
                    cell.number_format = '#,##0.00;[Red]-#,##0.00'
    params = wb.create_sheet("Parametros")
    params.append(["Campo", "Valor"])
    params.append(["Fuente de escenarios", "Módulo 1 · medida histórica P"])
    params.append(["ID de corrida P", json.loads((out / "resumen_cobertura.json").read_text(encoding="utf-8"))["source"]["run_id"]])
    summary = json.loads((out / "resumen_cobertura.json").read_text(encoding="utf-8"))
    for key, value in summary["source"].items():
        params.append([f"source.{key}", value])
    for operation in ("buyer", "seller"):
        op = summary[operation]
        params.append([f"{operation}.notional_usd", op["notional_usd"]])
        params.append([f"{operation}.coverage_ratio", op["coverage_ratio"]])
        params.append([f"{operation}.strike", op["strike"]])
        params.append([f"{operation}.option_type", op["option_type"]])
        params.append([f"{operation}.premium_method", op["premium_method"]])
        params.append([f"{operation}.premium_per_usd_initial", op["premium_per_usd_initial"]])
        params.append([f"{operation}.premium_per_usd_at_maturity", op["premium_per_usd_at_maturity"]])
        params.append([f"{operation}.premium_total_at_maturity_cop", op["premium_total_at_maturity_cop"]])
    params.freeze_panes = "A2"
    for cell in params[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="183B56")
    params.column_dimensions["A"].width = 42
    params.column_dimensions["B"].width = 45
    for row in params.iter_rows(min_row=2):
        for cell in row:
            if isinstance(cell.value, (int, float)):
                cell.number_format = '#,##0.000000;[Red]-#,##0.000000'
    target = out / "reporte_cobertura.xlsx"
    wb.save(target)
    return target
