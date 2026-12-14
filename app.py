from __future__ import annotations

from io import BytesIO
from pathlib import Path
import hashlib
import html

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from trm_core.data import normalize_daily, estimate
from trm_core.simulation import statistics as simulation_statistics
from trm_core.simulation_report import trajectory_figure, histogram_figure
from trm_core.options import OptionType
from trm_core.options_report import payoff_histogram_figure, price_comparison_figure
from trm_core.hedging import summarize_coverage, extreme_scenario_table
from trm_core.hedging_report import coverage_comparison_figure, outcome_percentile_figure
from trm_core.advanced import (
    evaluate_forward_hedge, build_risk_table, premium_sensitivity,
    garman_kohlhagen_greeks, strike_comparison,
)
from ui.workflows import (
    run_historical_simulation, run_option_valuation,
    option_quote_compatibility, run_coverage_bundle, risk_reduction_pct,
)
from ui.exporters import (
    simulation_excel, simulation_csv, option_excel, coverage_excel,
    coverage_csv, results_zip, advanced_excel,
)
from ui.presentation import CSS, style_figure, percentile_fan, history_figure
from ui.advanced_export import (
    build_sensitivity_export, build_advanced_parameters,
    build_strike_comparison_export,
)


APP_VERSION = "1.1.4"
ROOT = Path(__file__).resolve().parent
DEFAULT_XLSX = ROOT / "data" / "processed" / "TRM_historica_2021_2026.xlsx"

PAGE_OPTIONS = [
    "Inicio",
    "Datos & calibración",
    "Simulación TRM",
    "Opciones FX",
    "Cobertura",
    "Laboratorio avanzado",
    "Exportaciones",
]

LEGACY_UI_COMPATIBILITY_LABELS = ("Datos históricos", "Módulo 1 · TRM", "Módulo 2 · Opciones", "Módulo 3 · Cobertura", "Exportaciones")

PAGE_LABELS = {
    "Inicio": "⌂  Inicio",
    "Datos & calibración": "▤  Datos & calibración",
    "Simulación TRM": "↗  Simulación TRM",
    "Opciones FX": "◇  Opciones FX",
    "Cobertura": "◈  Cobertura",
    "Laboratorio avanzado": "⊞  Laboratorio avanzado",
    "Exportaciones": "↓  Exportaciones",
}

st.set_page_config(
    page_title="FX Compass | TRM y cobertura",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.html(CSS)


def _chart(fig, **kwargs):
    return st.plotly_chart(style_figure(fig), **kwargs)


def money(value: float, decimals: int = 2) -> str:
    return f"${value:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(value: float, decimals: int = 3) -> str:
    return f"{value * 100:.{decimals}f}%".replace(".", ",")


def _clear_dependent_results():
    for key in ("p_result", "q_result", "q_valuation", "coverage_bundle"):
        st.session_state[key] = None
    st.session_state["coverage_signature"] = None


def _load_default_daily():
    if not DEFAULT_XLSX.exists():
        raise FileNotFoundError(f"No se encontró la base histórica: {DEFAULT_XLSX}")
    raw = pd.read_excel(DEFAULT_XLSX, sheet_name="TRM diaria", engine="openpyxl")
    return normalize_daily(raw)


def _load_source_data():
    uploaded = st.session_state.get("uploaded_trm")
    if uploaded is None:
        file_bytes = DEFAULT_XLSX.read_bytes()
        source_label = "Base histórica incluida en el proyecto"
        sheet = "TRM diaria"
        raw = pd.read_excel(BytesIO(file_bytes), sheet_name=sheet, engine="openpyxl")
    else:
        file_bytes = uploaded.getvalue()
        try:
            book = pd.ExcelFile(BytesIO(file_bytes), engine="openpyxl")
            sheet_names = book.sheet_names
        except Exception as exc:
            raise ValueError(f"No fue posible abrir el archivo Excel: {exc}") from exc
        if not sheet_names:
            raise ValueError("El archivo Excel no contiene hojas.")
        chosen = st.session_state.get("upload_sheet")
        if chosen not in sheet_names:
            chosen = sheet_names[0]
        sheet = chosen
        raw = pd.read_excel(BytesIO(file_bytes), sheet_name=sheet, engine="openpyxl")
        source_label = f"Archivo cargado por el usuario · hoja: {sheet}"
    token = hashlib.sha256(file_bytes + sheet.encode("utf-8")).hexdigest()
    daily = normalize_daily(raw)
    params = estimate(daily)
    if st.session_state.get("data_token") != token:
        st.session_state.data_token = token
        st.session_state.daily_data = daily
        st.session_state.estimated_params = params.to_dict()
        st.session_state.effective_params = {
            "spot": params.spot, "mu": params.mu, "sigma": params.sigma,
        }
        st.session_state.data_source_label = source_label
        _clear_dependent_results()
    else:
        st.session_state.daily_data = daily
        st.session_state.estimated_params = params.to_dict()
        st.session_state.data_source_label = source_label
    return daily, params


def _metric_row(items):
    cols = st.columns(len(items))
    for col, (label, value, delta) in zip(cols, items):
        col.metric(label, value, delta)


def _result_is_current_p() -> bool:
    result = st.session_state.get("p_result")
    params = st.session_state.get("effective_params")
    if result is None or params is None:
        return False
    c = result.config
    return (
        np.isclose(c.spot, params["spot"], rtol=0, atol=1e-9)
        and np.isclose(c.mu, params["mu"], rtol=0, atol=1e-12)
        and np.isclose(c.sigma, params["sigma"], rtol=0, atol=1e-12)
    )


def _hero_html(title: str, subtitle: str, icon: str, eyebrow: str, chips: list[str] | None = None, motion: int = 0) -> str:
    chips = chips or []
    chips_html = "".join(f'<span class="hero-chip">{html.escape(chip)}</span>' for chip in chips)
    view = {
        "Centro de mando FX": "home", "Datos & calibración": "data",
        "Simulación TRM": "simulation", "Opciones FX": "options",
        "Cobertura": "hedge", "Laboratorio avanzado": "lab",
        "Exportaciones": "export",
    }.get(title, "home")
    return f'''
    <section data-view="{view}" class="hero-shell fx-enter-{'a' if motion % 2 == 0 else 'b'}">
      <div class="hero-copy">
        <div class="eyebrow">{html.escape(eyebrow)}</div>
        <h1>{html.escape(title)}</h1>
        <p>{html.escape(subtitle)}</p>
        <div class="hero-chip-row">{chips_html}</div>
      </div>
      <div class="hero-art" aria-hidden="true">
        <div class="fx-hero-mark"><span class="fx-mark-letter">FX</span><span class="fx-mark-slash"></span><span class="fx-mark-slash fx-mark-slash-small"></span></div>
      </div>
    </section>
    '''


def _show_header(title: str, subtitle: str, *, icon: str = "", eyebrow: str = "FX COMPASS", chips: list[str] | None = None):
    st.html(_hero_html(title, subtitle, icon, eyebrow, chips, motion=st.session_state.get("nav_motion", 0)))


def _show_section_head(pill: str, title: str, subtitle: str):
    st.html(
        f'''
        <div class="section-head">
          <div class="section-pill">{html.escape(pill)}</div>
          <div class="section-title">{html.escape(title)}</div>
          <p class="section-subtitle">{html.escape(subtitle)}</p>
        </div>
        ''',
    )


def _show_note_card(text: str):
    st.html(f'<div class="note-card">{text}</div>')


def _navigate(page):
    if st.session_state.get("navigation") != page:
        st.session_state["nav_motion"] = st.session_state.get("nav_motion", 0) + 1
    st.session_state["navigation"] = page


def _render_sidebar_navigation():
    """Botones nativos de ancho completo; se conserva el estado al navegar."""
    page = st.session_state.get("navigation", "Inicio")
    if page not in PAGE_OPTIONS:
        page = "Inicio"
        st.session_state["navigation"] = page
    st.html('<div class="nav-heading">ESPACIO DE TRABAJO</div>')
    for destination in PAGE_OPTIONS:
        st.button(PAGE_LABELS[destination], key=f"fx_nav_{destination}",
                  type="primary" if destination == page else "secondary",
                  use_container_width=True, on_click=_navigate, args=(destination,))
    return page


def _render_route_cards(states):
    # Tarjeta y botón en una misma columna nativa; HTML sin parser Markdown.
    for col, (icon, title, desc, ready, page) in zip(st.columns(len(states)), states):
        with col:
            status = "Listo" if ready else "Pendiente"
            cls = "ready" if ready else "wait"
            st.html(
                f'<div class="route-card">'
                f'<div class="route-icon" aria-hidden="true">{html.escape(icon)}</div>'
                f'<div class="route-title">{html.escape(title)}</div>'
                f'<div class="route-desc">{html.escape(desc)}</div>'
                f'<span class="route-tag {cls}">{status}</span>'
                '</div>'
            )
            st.button(f"Abrir {title}", key=f"home_{page}", on_click=_navigate,
                      args=(page,), use_container_width=True)


def _session_snapshot_card(daily, params):
    p = st.session_state.get("p_result")
    q = st.session_state.get("q_valuation")
    bundle = st.session_state.get("coverage_bundle")
    p_text = p.metadata.run_id[:12] if p is not None and _result_is_current_p() else "No generado"
    q_text = st.session_state.q_result.metadata.run_id[:12] if st.session_state.get("q_result") is not None else "No generado"
    c_text = "Activo" if bundle is not None else "Pendiente"
    html_block = f'''
    <div class="mosaic-card">
      <h4>Snapshot de la sesión</h4>
      <p>Unifica datos, supuestos y resultados vigentes para facilitar una demostración clara durante la sustentación.</p>
      <ul class="mosaic-list">
        <li><strong>Fuente:</strong> {html.escape(st.session_state.data_source_label)}</li>
        <li><strong>Periodo histórico:</strong> {params.start} → {params.end}</li>
        <li><strong>ID escenarios P:</strong> {html.escape(p_text)}</li>
        <li><strong>ID valoración Q:</strong> {html.escape(q_text)}</li>
        <li><strong>Estado de cobertura:</strong> {html.escape(c_text)}</li>
        <li><strong>Modo:</strong> Web · cálculos en el servidor de la aplicación</li>
      </ul>
    </div>
    '''
    st.html(html_block)


def _show_home(daily, params):
    _show_header(
        "Centro de mando FX",
        "Una experiencia visual diseñada para explicar la incertidumbre cambiaria, valorar derivados FX y defender decisiones de cobertura con claridad profesional.",
        eyebrow="LABORATORIO DIGITAL DE RIESGO CAMBIARIO",
        chips=[
            "Simulación P",
            "Valoración Q",
            "Cobertura importador/exportador",
            "Edición web reproducible",
        ],
    )
    _metric_row([
        ("TRM spot · COP/USD", money(st.session_state.effective_params["spot"]), None),
        ("Volatilidad anual", pct(st.session_state.effective_params["sigma"]), None),
        ("Tendencia anual", pct(st.session_state.effective_params["mu"]), None),
        ("Observaciones históricas", f"{params.observations:,}", None),
    ])
    st.caption(
        f"Serie: {params.start} a {params.end} · Fuente: {st.session_state.data_source_label}. "
        "El spot corresponde al último dato cargado, no a una cotización en vivo."
    )

    p = st.session_state.get("p_result")
    q = st.session_state.get("q_valuation")
    bundle = st.session_state.get("coverage_bundle")
    states = [
        ("P", "Simular escenarios P", "Proyecta trayectorias de la TRM con el Movimiento Browniano Geométrico calibrado en la historia.", p is not None and _result_is_current_p(), "Simulación TRM"),
        ("Q", "Valorar opciones FX", "Calcula primas Call y Put con Monte Carlo y Garman-Kohlhagen bajo la medida neutral al riesgo.", q is not None, "Opciones FX"),
        ("FX", "Analizar cobertura", "Evalúa el efecto de Call, Put y exposición residual sobre exactamente los mismos escenarios P.", bundle is not None, "Cobertura"),
    ]
    _show_section_head("Ruta principal", "Flujo de análisis recomendado", "Simula el mercado, valora las opciones y analiza la cobertura. Los estados indican qué resultados están disponibles.")
    st.progress(sum(int(x[3]) for x in states) / 3, text=f"{sum(int(x[3]) for x in states)} de 3 hitos con resultados vigentes")
    _render_route_cards(states)

    _show_section_head("Panorama del mercado", "Lectura rápida del contexto histórico", "Combina una vista amplia del comportamiento USD/COP con un snapshot operativo de la sesión actual.")
    left, right = st.columns([1.6, 1])
    with left:
        _chart(history_figure(daily), use_container_width=True)
    with right:
        _session_snapshot_card(daily, params)

    if p is not None and _result_is_current_p():
        stats = simulation_statistics(p)
        _show_section_head("Mapa de incertidumbre", "Perspectiva diaria del horizonte simulado", "Las bandas muestran la dispersión de escenarios P y ayudan a explicar la asimetría del riesgo a lo largo del tiempo.")
        _metric_row([
            ("P5 · TRM", money(stats['p5']), None),
            ("Mediana · TRM", money(stats['median']), None),
            ("P95 · TRM", money(stats['p95']), None),
        ])
        _chart(percentile_fan(p), use_container_width=True)
        st.caption("Las bandas P5–P95 y P25–P75 describen percentiles empíricos de los escenarios P por día; no son intervalos de confianza de la media.")
    if bundle is not None and p is not None and bundle.buyer.source_run_id == p.metadata.run_id:
        _show_section_head("Escenario narrativo", "Impacto de la cobertura en un vistazo", "Explora una escena representativa y traduce el resultado financiero en una tasa efectiva fácil de comunicar.")
        _scenario_lab(bundle, key="home")
    st.caption("Edición web · P para exposición comercial / Q para valorar primas · Requiere Internet.")
    st.html("""<footer class="fx-credits" aria-label="Autores del proyecto">
      <div class="fx-credits-mark" aria-hidden="true">FX</div>
      <div class="fx-credits-main"><div class="fx-credits-label">DESARROLLADO POR</div>
        <div class="fx-credit-names"><span>Miguel Ángel Ciro García</span><span>Jaider José Arcila Pérez</span></div>
        <p>Proyecto académico · Laboratorio de riesgo cambiario USD/COP</p>
      </div>
    </footer>""")


def _scenario_lab(bundle, key):
    """Lectura interactiva de la tabla extrema ya calculada por el motor."""
    c1, c2 = st.columns(2)
    op = c1.radio("Operación", ["Importador · Call", "Exportador · Put"], horizontal=True, key=f"lab_op_{key}")
    buyer = op.startswith("Importador")
    result = bundle.buyer if buyer else bundle.seller
    percentile = c2.selectbox("Percentil de la TRM", [5, 25, 50, 75, 95], index=4 if buyer else 0,
                              format_func=lambda x: f"P{x}", key=f"lab_pct_{key}_{buyer}")
    row = next(r for r in extreme_scenario_table(result) if r["percentile_trm"] == percentile)
    _metric_row([
        ("TRM del escenario", money(row['trm_terminal_cop_usd']), None),
        ("Sin cobertura · COP", money(row['result_unhedged_cop'], 0), None),
        ("Con cobertura · COP", money(row['result_hedged_cop'], 0), None),
        ("Beneficio neto · COP", money(row['net_benefit_cop'], 0), None),
    ])
    st.caption(
        f"Tasa efectiva con cobertura: {money(row['effective_rate_hedged'])} COP/USD. "
        f"{'Un beneficio positivo reduce el costo del importador.' if buyer else 'Un beneficio positivo aumenta el ingreso del exportador.'} "
        "P95 es adverso para el comprador y P5 para el vendedor."
    )


def _show_data(daily, params):
    _show_header(
        "Datos & calibración",
        "El punto de partida del análisis: una serie histórica limpia, trazable y editable para construir supuestos defendibles.",
        eyebrow="BASE HISTÓRICA Y SUPUESTOS",
        chips=["Serie diaria", "Ajuste manual opcional", "Trazabilidad de parámetros"],
    )
    _show_section_head("Fuente y consistencia", "Serie base del proyecto", "Carga una serie histórica, revisa el periodo observado y define los parámetros efectivos que alimentarán toda la aplicación.")
    st.write(f"**Origen:** {st.session_state.data_source_label}")
    st.write(f"**Periodo:** {params.start} a {params.end} · **Precios:** {params.observations:,} · **Rendimientos:** {params.returns:,}")
    fig = px.line(daily, x="fecha", y="trm", labels={"fecha": "Fecha", "trm": "TRM (COP/USD)"})
    fig.update_layout(template="plotly_white", height=420)
    _chart(fig, use_container_width=True)

    _show_section_head("Parámetros estimados", "Calibración automática", "Se obtienen a partir de la historia diaria y luego puedes conservarlos o sobreescribirlos con supuestos manuales.")
    _metric_row([
        ("Spot estimado", money(params.spot), "COP/USD"),
        ("μ anualizado", pct(params.mu), "MBG histórico"),
        ("σ anualizada", pct(params.sigma), "Desviación log"),
        ("Rendimiento log diario", f"{params.mean_daily:.6f}", "Media diaria"),
    ])

    _show_section_head("Parámetros efectivos", "Motor de trabajo activo", "Los cambios aquí impactan la simulación, la valoración y la cobertura. Para proteger la trazabilidad, toda modificación invalida resultados dependientes.")
    current = st.session_state.effective_params
    with st.form("effective_parameters_form"):
        c1, c2, c3 = st.columns(3)
        spot = c1.number_input("Spot efectivo (COP/USD)", min_value=0.01, value=float(current["spot"]), step=1.0, format="%.4f")
        mu_pct = c2.number_input("Tendencia μ anual (%)", value=float(current["mu"] * 100), step=0.1, format="%.6f")
        sigma_pct = c3.number_input("Volatilidad σ anual (%)", min_value=0.0, value=float(current["sigma"] * 100), step=0.1, format="%.6f")
        save_params = st.form_submit_button("Aplicar parámetros", type="primary", use_container_width=True)
    if save_params:
        if not np.all(np.isfinite([spot, mu_pct, sigma_pct])) or spot <= 0 or sigma_pct < 0:
            st.error("Los parámetros deben ser finitos; spot positivo y volatilidad no negativa.")
        else:
            st.session_state.effective_params = {
                "spot": float(spot), "mu": float(mu_pct / 100), "sigma": float(sigma_pct / 100)
            }
            _clear_dependent_results()
            st.success("Parámetros aplicados. Los resultados anteriores se invalidaron.")
            st.rerun()
    if st.button("Restablecer parámetros estimados", use_container_width=False):
        st.session_state.effective_params = {"spot": params.spot, "mu": params.mu, "sigma": params.sigma}
        _clear_dependent_results()
        st.rerun()
    if st.session_state.effective_params != {"spot": params.spot, "mu": params.mu, "sigma": params.sigma}:
        st.warning("Estás trabajando con parámetros manuales distintos de la estimación histórica.")
    with st.expander("Ver datos procesados y rendimientos logarítmicos"):
        st.dataframe(daily, use_container_width=True, hide_index=True)
    st.download_button(
        "Descargar base histórica procesada (CSV)",
        daily.to_csv(index=False).encode("utf-8-sig"),
        file_name="TRM_historica_procesada.csv",
        mime="text/csv",
    )
    if DEFAULT_XLSX.exists():
        st.download_button(
            "Descargar Excel histórico original del proyecto",
            DEFAULT_XLSX.read_bytes(),
            file_name="TRM_historica_2021_2026.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


def _show_module1():
    _show_header(
        "Simulación TRM",
        "Genera escenarios diarios bajo la medida histórica P para convertir la incertidumbre cambiaria en una distribución cuantificable.",
        eyebrow="ESCENARIOS HISTÓRICOS P",
        chips=["Movimiento Browniano Geométrico", "Semilla reproducible", "Trayectorias y percentiles"],
    )
    p = st.session_state.effective_params
    _show_note_card("<strong>Lectura del modelo:</strong> la tendencia μ y la volatilidad σ provienen de la calibración histórica o de los ajustes manuales. Esta simulación genera los escenarios que luego reutiliza la cobertura.")
    st.caption("Edición web: hasta 10.000 escenarios y 750.000 precios diarios por matriz (incluye día cero).")
    with st.form("simulation_form"):
        c1, c2, c3 = st.columns(3)
        days = c1.number_input("Horizonte (días calendario)", min_value=1, max_value=3650, value=90, step=1)
        scenarios = c2.number_input("Número de escenarios", min_value=2, max_value=10000, value=5000, step=500)
        reproducible = c3.checkbox("Usar semilla reproducible", value=True)
        seed = c3.number_input("Semilla", min_value=0, max_value=2147483647, value=42, step=1, disabled=not reproducible)
        st.caption(f"Spot {money(p['spot'])} · μ {pct(p['mu'])} · σ {pct(p['sigma'])} · Δt = 1/365.")
        run = st.form_submit_button("Ejecutar simulación P", type="primary", use_container_width=True)
    if run:
        try:
            if (int(days) + 1) * int(scenarios) > 750_000:
                raise ValueError("Edición web: máximo 750.000 precios por matriz. Reduce los días o escenarios; la edición local admite matrices mayores.")
            with st.spinner("Generando trayectorias diarias..."):
                result = run_historical_simulation(
                    spot=p["spot"], mu=p["mu"], sigma=p["sigma"],
                    horizon_days=int(days), n_scenarios=int(scenarios),
                    seed=int(seed) if reproducible else None,
                )
            st.session_state.p_result = result
            st.session_state.coverage_bundle = None
            st.success(f"Simulación completada · ID {result.metadata.run_id[:12]} · {result.config.n_scenarios:,} escenarios.")
        except Exception as exc:
            st.session_state.p_result = None
            st.session_state.coverage_bundle = None
            st.error(f"No fue posible ejecutar la simulación: {exc}")
    result = st.session_state.get("p_result")
    if result is None:
        st.info("Configura el horizonte y ejecuta la simulación para consultar los resultados.")
        return
    if not _result_is_current_p():
        st.warning("La simulación disponible fue calculada con parámetros anteriores. Vuelve a ejecutarla para actualizarla.")
        return
    stats = simulation_statistics(result)
    _show_section_head("Resultados terminales", "Lectura central del horizonte", "Combina estadísticos descriptivos con visualizaciones complementarias para entender la distribución terminal de la TRM.")
    _metric_row([
        ("Promedio", money(stats["mean"]), "COP/USD"),
        ("Mediana", money(stats["median"]), "COP/USD"),
        ("Desviación estándar", money(stats["std"]), "COP/USD"),
        ("P5", money(stats["p5"]), "COP/USD"),
        ("P95", money(stats["p95"]), "COP/USD"),
    ])
    col1, col2 = st.columns([1.18, 1])
    with col1:
        _chart(trajectory_figure(result), use_container_width=True)
    with col2:
        _chart(histogram_figure(result), use_container_width=True)
    _chart(percentile_fan(result), use_container_width=True)
    st.caption("Bandas de percentiles empíricos P5–P95 y P25–P75 por día; no son intervalos de confianza.")
    stat_frame = pd.DataFrame([{"Indicador": k, "Valor (COP/USD)": v} for k, v in stats.items()])
    st.dataframe(stat_frame, use_container_width=True, hide_index=True)
    st.caption(
        f"Medida P · ID: {result.metadata.run_id} · Semilla: {result.metadata.seed} · "
        f"{result.config.horizon_days} días · {result.config.n_scenarios:,} escenarios."
    )
    st.download_button(
        "Descargar resultados · Simulación TRM (Excel)", simulation_excel(result),
        file_name="modulo1_simulacion_TRM.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    st.download_button(
        "Descargar escenarios terminales (CSV)", simulation_csv(result),
        file_name="modulo1_escenarios_terminales.csv", mime="text/csv"
    )


def _show_module2():
    _show_header(
        "Opciones FX",
        "Valora opciones europeas sobre la TRM con una interfaz más editorial y un contraste visual que facilite la sustentación.",
        eyebrow="VALORACIÓN NEUTRAL AL RIESGO Q",
        chips=["Call y Put", "Monte Carlo", "Garman-Kohlhagen", "Tasas 8 % / 4 %"],
    )
    p = st.session_state.effective_params
    _show_note_card("<strong>Interpretación:</strong> la valoración Q utiliza el diferencial <em>rd − rf</em> y no la tendencia histórica μ. Los escenarios Q sirven para valorar primas, no para medir la exposición comercial.")
    st.caption("Edición web: hasta 10.000 escenarios y 750.000 precios diarios por matriz (incluye día cero).")
    with st.form("option_form"):
        c1, c2, c3 = st.columns(3)
        data_key = str(st.session_state.get("data_token", "default"))[:10]
        spot = c1.number_input("Spot S₀ (COP/USD)", min_value=0.01, value=float(p["spot"]), step=1.0, format="%.4f", key=f"q_spot_{data_key}")
        strike = c2.number_input("Strike K (COP/USD)", min_value=0.01, value=float(p["spot"]), step=1.0, format="%.4f", key=f"q_strike_{data_key}")
        sigma_pct = c3.number_input("Volatilidad σ anual (%)", min_value=0.0, value=float(p["sigma"] * 100), step=0.1, format="%.6f", key=f"q_sigma_{data_key}")
        c4, c5, c6, c7 = st.columns(4)
        rd = c4.number_input("Tasa doméstica rd (%)", value=8.0, step=0.25, format="%.4f", key="q_rd_pct_v072")
        rd_convention_label = c5.selectbox("Convención rd", ["Efectiva anual", "Continua"], index=0, key="q_rd_convention_v072")
        rf = c6.number_input("Tasa extranjera rf (%)", value=4.0, step=0.25, format="%.4f", key="q_rf_pct_v072")
        rf_convention_label = c7.selectbox("Convención rf", ["Efectiva anual", "Continua"], index=0, key="q_rf_convention_v072")
        c8, c9, c10 = st.columns(3)
        days = c8.number_input("Días al vencimiento", min_value=1, max_value=3650, value=90, step=1)
        scenarios = c9.number_input("Número de escenarios Q", min_value=2, max_value=10000, value=5000, step=500)
        option_label = c10.selectbox("Opción seleccionada", ["Call", "Put"])
        reproducible = st.checkbox("Usar semilla reproducible", value=True, key="q_reproducible")
        seed = st.number_input("Semilla Q", min_value=0, max_value=2147483647, value=42, step=1, disabled=not reproducible, key="q_seed")
        st.caption("Las tasas se ingresan como porcentajes. Cada una puede tener su propia convención. La conversión EA a continua es r = ln(1 + iEA).")
        st.info("Configuración base aprobada para este proyecto: rd = 8 % EA y rf = 4 % EA. Son supuestos de trabajo definidos para el análisis, no cotizaciones de mercado en tiempo real. Puedes modificarlos para estudiar otros escenarios.")
        run = st.form_submit_button("Valorar opciones", type="primary", use_container_width=True)
    if run:
        rd_conv = "effective_annual" if rd_convention_label == "Efectiva anual" else "continuous"
        rf_conv = "effective_annual" if rf_convention_label == "Efectiva anual" else "continuous"
        rate_rd = float(rd / 100)
        rate_rf = float(rf / 100)
        try:
            if (int(days) + 1) * int(scenarios) > 750_000:
                raise ValueError("Edición web: máximo 750.000 precios por matriz. Reduce los días o escenarios; la edición local admite matrices mayores.")
            with st.spinner("Simulando escenarios Q y valorando Call/Put..."):
                q_result, valuation = run_option_valuation(
                    spot=spot, strike=strike, sigma=sigma_pct / 100,
                    rd_input=rate_rd, rf_input=rate_rf,
                    rd_convention=rd_conv, rf_convention=rf_conv,
                    horizon_days=int(days), n_scenarios=int(scenarios),
                    seed=int(seed) if reproducible else None,
                    option_type=option_label.lower(),
                )
            st.session_state.q_result = q_result
            st.session_state.q_valuation = valuation
            st.session_state.coverage_bundle = None
            st.success(f"Valoración completada · ID Q {q_result.metadata.run_id[:12]}.")
        except Exception as exc:
            st.session_state.q_result = None
            st.session_state.q_valuation = None
            st.session_state.coverage_bundle = None
            st.error(f"No fue posible valorar las opciones: {exc}")
    q_result = st.session_state.get("q_result")
    valuation = st.session_state.get("q_valuation")
    if q_result is None or valuation is None:
        st.info("Ingresa los parámetros y ejecuta la valoración para obtener las primas.")
        return
    _show_section_head("Comparación de primas", "Chequeo cruzado de metodologías", "La prima Monte Carlo se compara contra Garman-Kohlhagen para reforzar la consistencia matemática de la valoración.")
    metrics = [valuation.call, valuation.put]
    c1, c2 = st.columns(2)
    for col, m in zip((c1, c2), metrics):
        with col:
            st.markdown(f"### {m.option_type.value.upper()}")
            st.metric("Prima Monte Carlo", f"{money(m.mc_price)} COP/USD")
            st.metric("Garman-Kohlhagen", f"{money(m.bsm_price)} COP/USD")
            st.write(f"Diferencia absoluta: **{money(m.absolute_difference)}**")
            st.write(f"Diferencia porcentual: **{('No definida' if m.percentage_difference is None else f'{m.percentage_difference:.4f}%')}**")
            st.write(f"Error estándar MC: **{money(m.standard_error)}**")
            st.write(f"IC 95 % MC: **[{money(m.ci95_low)}; {money(m.ci95_high)}]**")
            st.caption("BSM dentro del IC 95 % Monte Carlo." if m.bsm_inside_mc_ci95 else "BSM fuera del IC 95 % Monte Carlo.")
    _chart(price_comparison_figure(valuation), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        _chart(payoff_histogram_figure(q_result, OptionType.CALL), use_container_width=True)
    with c2:
        _chart(payoff_histogram_figure(q_result, OptionType.PUT), use_container_width=True)
    parity = valuation.call_put_parity_bsm_residual
    st.caption(f"Control de paridad Call-Put BSM · residuo numérico: {parity:.3e}. Medida Q · ID: {q_result.metadata.run_id}.")
    st.download_button(
        "Descargar valoración · Opciones FX (Excel)", option_excel(q_result, valuation),
        file_name="modulo2_valoracion_opciones.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


def _show_module3():
    _show_header(
        "Cobertura",
        "Convierte la valoración de derivados en decisiones concretas para importador y exportador, preservando la trazabilidad de escenarios y primas.",
        eyebrow="ESTRATEGIAS DE PROTECCIÓN CAMBIARIA",
        chips=["Call para importador", "Put para exportador", "Cobertura parcial o total"],
    )
    source = st.session_state.get("p_result")
    if source is None or not _result_is_current_p():
        st.warning("Primero ejecuta una simulación vigente de Simulación TRM. La cobertura exige escenarios históricos P y parámetros actuales.")
        return
    _show_note_card(
        f"<strong>Fuente de escenarios:</strong> P · {source.config.n_scenarios:,} escenarios · <strong>Horizonte:</strong> {source.config.horizon_days} días · ID <code>{source.metadata.run_id}</code>. "
        "El plazo se hereda de la simulación P para garantizar consistencia total entre simulación y cobertura."
    )
    q_result = st.session_state.get("q_result")
    valuation = st.session_state.get("q_valuation")
    premium_mode = st.selectbox("Origen de la prima", ["Garman-Kohlhagen", "Monte Carlo", "Manual"])
    with st.form("coverage_form"):
        c1, c2, c3 = st.columns(3)
        notional = c1.number_input("Monto de operación (USD)", min_value=1.0, value=100000.0, step=10000.0, format="%.2f")
        strike = c2.number_input("Strike K (COP/USD)", min_value=0.01, value=float(source.config.spot), step=1.0, format="%.4f", key=f"coverage_strike_{source.metadata.run_id[:10]}")
        coverage_pct = c3.slider("Porcentaje de cobertura", min_value=0, max_value=100, value=100, step=5)
        c4, c5, c6 = st.columns(3)
        premium_call = c4.number_input("Prima Call manual (COP/USD)", min_value=0.0, value=100.0, step=1.0, disabled=premium_mode != "Manual")
        premium_put = c5.number_input("Prima Put manual (COP/USD)", min_value=0.0, value=100.0, step=1.0, disabled=premium_mode != "Manual")
        manual_rd_pct = c6.number_input("rd para capitalizar prima manual (%)", value=0.0, step=0.25, disabled=premium_mode != "Manual")
        capitalize = st.checkbox("Capitalizar prima hasta vencimiento", value=True)
        if premium_mode != "Manual":
            compatible, reason = option_quote_compatibility(source, q_result, strike=strike)
            if compatible:
                st.success(reason)
            else:
                st.warning(reason + " Puedes ejecutar Opciones FX con parámetros compatibles o utilizar primas manuales.")
        run = st.form_submit_button("Calcular cobertura para comprador y vendedor", type="primary", use_container_width=True)
    if run:
        try:
            with st.spinner("Evaluando ambas operaciones sobre los mismos escenarios P..."):
                bundle = run_coverage_bundle(
                    source, option_result=q_result, valuation=valuation,
                    notional_usd=float(notional), strike=float(strike),
                    coverage_ratio=float(coverage_pct / 100), premium_mode=premium_mode,
                    premium_call_manual=float(premium_call), premium_put_manual=float(premium_put),
                    manual_rd_continuous=float(manual_rd_pct / 100),
                    capitalize_premium=bool(capitalize),
                )
            st.session_state.coverage_bundle = bundle
            st.session_state.coverage_signature = (
                float(notional), float(strike), int(coverage_pct), premium_mode,
                float(premium_call), float(premium_put), float(manual_rd_pct), bool(capitalize),
            )
            st.success("Cobertura calculada. Comprador y vendedor reutilizan el mismo ID de escenarios P.")
        except Exception as exc:
            st.session_state.coverage_bundle = None
            st.session_state.coverage_signature = None
            st.error(f"No fue posible calcular la cobertura: {exc}")
    bundle = st.session_state.get("coverage_bundle")
    if bundle is None:
        st.info("Configura la operación y calcula las estrategias para ver los resultados.")
        return
    if bundle.buyer.source_run_id != source.metadata.run_id:
        st.warning("La cobertura guardada corresponde a una simulación P anterior. Vuelve a calcularla.")
        return
    current_signature = (
        float(notional), float(strike), int(coverage_pct), premium_mode,
        float(premium_call), float(premium_put), float(manual_rd_pct), bool(capitalize),
    )
    if st.session_state.get("coverage_signature") != current_signature:
        st.warning("Los parámetros del formulario cambiaron después del último cálculo. Ejecuta nuevamente la cobertura para actualizar los resultados.")
        return
    buyer, seller = bundle.buyer, bundle.seller

    def reduction_label(result):
        value = risk_reduction_pct(result)
        return "No definida (riesgo inicial cero)" if value is None else f"{value:.2f}%"

    buyer_summary, seller_summary = summarize_coverage(buyer), summarize_coverage(seller)
    _show_section_head("Importador", "Costo total con y sin Call", "La lectura visual se centra en el efecto de la cobertura sobre el costo medio y la dispersión del resultado.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Costo medio sin cobertura", money(buyer_summary["unhedged"]["mean"], 0))
    c2.metric("Costo medio con Call", money(buyer_summary["hedged"]["mean"], 0))
    c3.metric("Desviación sin cobertura", money(buyer_summary["unhedged"]["std"], 0))
    c4.metric("Desviación con Call", money(buyer_summary["hedged"]["std"], 0))
    _chart(coverage_comparison_figure(buyer), use_container_width=True)
    st.write(f"Reducción de desviación estándar: **{reduction_label(buyer)}** · Probabilidad de beneficio neto positivo: **{buyer_summary['probability_positive_net_benefit_pct']:.2f}%**.")

    _show_section_head("Exportador", "Ingreso total con y sin Put", "El diseño enfatiza la lectura simétrica del caso vendedor para facilitar la comparación durante la exposición.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ingreso medio sin cobertura", money(seller_summary["unhedged"]["mean"], 0))
    c2.metric("Ingreso medio con Put", money(seller_summary["hedged"]["mean"], 0))
    c3.metric("Desviación sin cobertura", money(seller_summary["unhedged"]["std"], 0))
    c4.metric("Desviación con Put", money(seller_summary["hedged"]["std"], 0))
    _chart(coverage_comparison_figure(seller), use_container_width=True)
    st.write(f"Reducción de desviación estándar: **{reduction_label(seller)}** · Probabilidad de beneficio neto positivo: **{seller_summary['probability_positive_net_benefit_pct']:.2f}%**.")

    _show_section_head("Laboratorio de escenarios", "Narrativa interactiva", "Aterriza la dispersión probabilística en un escenario puntual y una tasa efectiva de cobertura fácil de comunicar.")
    _scenario_lab(bundle, key="coverage")

    _show_section_head("Escenarios extremos", "Percentiles críticos de la TRM", "P95 de la TRM es adverso para el importador; P5 para el exportador. La tabla resume resultado neto y tasa efectiva cubierta.")
    extreme = []
    for label, result in (("Comprador", buyer), ("Vendedor", seller)):
        for row in extreme_scenario_table(result):
            extreme.append({
                "Operación": label, "Percentil TRM": f"P{row['percentile_trm']}",
                "TRM (COP/USD)": row["trm_terminal_cop_usd"],
                "Resultado sin cobertura (COP)": row["result_unhedged_cop"],
                "Resultado con cobertura (COP)": row["result_hedged_cop"],
                "Beneficio neto (COP)": row["net_benefit_cop"],
                "Tasa efectiva cubierta": row["effective_rate_hedged"],
            })
    st.dataframe(pd.DataFrame(extreme), use_container_width=True, hide_index=True)
    st.caption("El beneficio neto descuenta el costo de la prima. Con cobertura parcial permanece exposición en la parte no cubierta.")

    _show_section_head("Sensibilidad al porcentaje cubierto", "Cobertura parcial vs total", "Se conserva la trazabilidad de la dispersión del resultado y del beneficio medio a medida que cambia la fracción cubierta.")
    ratio_rows = []
    for operation, results in (("Comprador", bundle.buyer_ratio_results), ("Vendedor", bundle.seller_ratio_results)):
        for result in results:
            summary = summarize_coverage(result)
            ratio_rows.append({
                "Operación": operation, "Cobertura": f"{result.config.coverage_ratio:.0%}",
                "Desviación con cobertura (COP)": summary["hedged"]["std"],
                "Beneficio medio (COP)": summary["net_benefit"]["mean"],
            })
    ratio_df = pd.DataFrame(ratio_rows)
    st.dataframe(ratio_df, use_container_width=True, hide_index=True)
    ratio_fig = px.line(
        ratio_df, x="Cobertura", y="Desviación con cobertura (COP)", color="Operación", markers=True,
        title="Desviación del resultado según porcentaje cubierto"
    )
    ratio_fig.update_layout(template="plotly_white")
    _chart(ratio_fig, use_container_width=True)
    _chart(outcome_percentile_figure(buyer, seller), use_container_width=True)
    st.caption(
        f"Escenarios P reutilizados · ID {buyer.source_run_id} · Prima Call {money(buyer.config.premium_quote.premium_per_usd)} · "
        f"Prima Put {money(seller.config.premium_quote.premium_per_usd)} COP/USD."
    )
    st.download_button(
        "Descargar reporte de cobertura (Excel)", coverage_excel(bundle),
        file_name="modulo3_cobertura_cambiaria.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    st.download_button(
        "Descargar escenarios de cobertura (CSV)", coverage_csv(bundle),
        file_name="modulo3_escenarios_cobertura.csv", mime="text/csv"
    )


def _show_advanced():
    _show_header(
        "Laboratorio avanzado",
        "Una capa de análisis complementario para cerrar la sustentación con sensibilidad, riesgo de cola, griegas y comparación de strikes.",
        eyebrow="CAPA ANALÍTICA COMPLEMENTARIA",
        chips=["Forward", "VaR/CVaR", "Sensibilidades", "Griegas", "Strikes"],
    )
    source = st.session_state.get("p_result")
    q_result = st.session_state.get("q_result")
    valuation = st.session_state.get("q_valuation")
    bundle = st.session_state.get("coverage_bundle")
    if source is None or not _result_is_current_p():
        st.warning("Ejecuta primero una simulación vigente de Simulación TRM.")
        return
    if q_result is None or valuation is None:
        st.warning("Ejecuta primero Opciones FX para disponer de tasas y parámetros de valoración Q.")
        return
    if bundle is None or bundle.buyer.source_run_id != source.metadata.run_id:
        st.warning("Ejecuta Cobertura con los escenarios P y las primas que deseas analizar. El laboratorio avanzado reutiliza esa cobertura.")
        return
    q = q_result.config
    if q.horizon_days != source.config.horizon_days:
        st.error("El vencimiento de Q debe coincidir con el horizonte de P para comparar las estrategias. Reejecuta Opciones FX con el mismo plazo.")
        return
    if not np.isclose(q.spot, source.config.spot, rtol=0.0, atol=1e-8):
        st.error("El spot de Q debe coincidir con el spot de la simulación P. Reejecuta Opciones FX con el spot vigente.")
        return

    notional = float(bundle.buyer.config.notional_usd)
    ratio = float(bundle.buyer.config.coverage_ratio)
    days = int(source.config.horizon_days)
    rd, rf = float(q.rd_continuous), float(q.rf_continuous)
    spot = float(source.config.spot)
    forward = evaluate_forward_hedge(source, notional_usd=notional,
                                     coverage_ratio=ratio, rd=rd, rf=rf,
                                     horizon_days=days)
    risk_df = build_risk_table(source, bundle, forward)
    forward_df = pd.DataFrame({
        "escenario_id": np.arange(1, source.config.n_scenarios + 1),
        "trm_terminal_cop_usd": source.coverage_terminal(days),
        "comprador_costo_sin_cobertura_cop": forward.buyer_cost_unhedged,
        "comprador_costo_forward_cop": forward.buyer_cost_forward,
        "vendedor_ingreso_sin_cobertura_cop": forward.seller_income_unhedged,
        "vendedor_ingreso_forward_cop": forward.seller_income_forward,
        "ID_simulacion_P": source.metadata.run_id,
    })
    params_df = build_advanced_parameters(source, q_result, bundle, forward, risk_df)

    _show_note_card(
        f"<strong>Trazabilidad:</strong> escenarios P <code>{source.metadata.run_id}</code> · valoración Q <code>{q_result.metadata.run_id}</code> · "
        f"{source.config.n_scenarios:,} escenarios · {days} días. El Forward y el VaR/CVaR reutilizan la distribución P; las primas y griegas se calculan con Garman-Kohlhagen bajo Q."
    )
    tab_forward, tab_sens, tab_strikes = st.tabs(["Forward y VaR/CVaR", "Sensibilidad y griegas", "Diferentes strikes"])

    with tab_forward:
        _show_section_head("Cobertura con Forward", "Comparación con la estrategia opcional", "Se ilustra el tipo forward teórico, su efecto sobre la exposición y la lectura de riesgo de cola bajo la distribución P.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Forward teórico", f"{money(forward.forward_rate)} COP/USD")
        c2.metric("Nominal cubierto", f"{money(notional * ratio, 0)} USD")
        c3.metric("Prima inicial", "$0 COP", help="Forward teórico sin prima inicial; se omiten basis, spreads, colateral y riesgo de contraparte.")
        st.latex(r"F_0=S_0 e^{(r_d-r_f)T}")
        st.write(f"Con rd = {pct(rd, 4)}, rf = {pct(rf, 4)} y T = {days}/365 años. La cobertura del {ratio:.0%} fija el tipo de cambio de esa fracción en {money(forward.forward_rate)} COP/USD.")
        profile_x = np.linspace(float(np.min(source.coverage_terminal(days))), float(np.max(source.coverage_terminal(days))), 100)
        profile = pd.DataFrame({
            "TRM terminal (COP/USD)": profile_x,
            "Comprador sin cobertura (COP)": notional * profile_x,
            "Comprador con Forward (COP)": notional * (ratio * forward.forward_rate + (1 - ratio) * profile_x),
            "Vendedor sin cobertura (COP)": notional * profile_x,
            "Vendedor con Forward (COP)": notional * (ratio * forward.forward_rate + (1 - ratio) * profile_x),
        })
        fig_imp = px.line(profile, x="TRM terminal (COP/USD)",
                          y=["Comprador sin cobertura (COP)", "Comprador con Forward (COP)"],
                          title="Importador · costo con y sin Forward")
        fig_imp.update_layout(template="plotly_white", yaxis_title="Costo (COP)", legend_title_text="Estrategia")
        _chart(fig_imp, use_container_width=True)
        fig_exp = px.line(profile, x="TRM terminal (COP/USD)",
                          y=["Vendedor sin cobertura (COP)", "Vendedor con Forward (COP)"],
                          title="Exportador · ingreso con y sin Forward")
        fig_exp.update_layout(template="plotly_white", yaxis_title="Ingreso (COP)", legend_title_text="Estrategia")
        _chart(fig_exp, use_container_width=True)
        st.caption("En un Forward de cobertura total, el costo del importador y el ingreso del exportador quedan fijados al tipo forward. La cobertura parcial conserva exposición en la fracción no cubierta.")

        _show_section_head("VaR y CVaR", "Riesgo de cola de cada estrategia", "La pérdida se define explícitamente frente al benchmark spot inicial y se resume mediante cuantil empírico y promedio de la cola adversa.")
        st.caption("Convención explícita: pérdida del importador = costo total − M·S₀; pérdida del exportador = M·S₀ − ingreso total. El benchmark es el valor de la operación al spot inicial. VaR es el cuantil de pérdidas; CVaR es la pérdida media de la cola empírica más adversa.")
        confidence_label = st.selectbox("Nivel de confianza", ["95 %", "99 %"], key="advanced_var_confidence")
        confidence_value = 0.95 if confidence_label == "95 %" else 0.99
        risk_view = risk_df[np.isclose(risk_df["Confianza"], confidence_value)].drop(columns=["Confianza", "ID simulación P"])
        st.dataframe(risk_view.style.format({c: "{:,.2f}" for c in ["VaR (COP)", "CVaR (COP)", "Pérdida media (COP)", "Probabilidad de pérdida (%)"]}), use_container_width=True, hide_index=True)
        st.download_button("Descargar tabla VaR/CVaR (CSV)", risk_df.to_csv(index=False).encode("utf-8-sig"), "var_cvar_TRM.csv", "text/csv")

    with tab_sens:
        _show_section_head("Sensibilidad de primas", "One-factor-at-a-time", "El laboratorio muestra cómo cambian las primas cuando se altera una variable mientras las demás permanecen constantes.")
        variable_labels = {
            "spot": "Spot S₀", "strike": "Strike K", "sigma": "Volatilidad σ",
            "rd": "Tasa doméstica rd", "rf": "Tasa extranjera rf", "horizon_days": "Vencimiento (días)"
        }
        selected_label = st.selectbox("Variable que deseas modificar", list(variable_labels.values()), key="advanced_sensitivity_variable")
        variable = next(k for k, label in variable_labels.items() if label == selected_label)
        sensitivity_df = premium_sensitivity(
            spot=q.spot, strike=q.strike, sigma=q.sigma,
            rd=q.rd_continuous, rf=q.rf_continuous,
            horizon_days=q.horizon_days, variable=variable,
        )
        sensitivity_df["ID valoración Q"] = q_result.metadata.run_id
        sensitivity_export_df = build_sensitivity_export(q, q_result.metadata.run_id)
        st.caption("El Excel incluye las seis variables; normalmente cinco puntos por variable, menos si el redondeo o los límites producen duplicados.")
        chart = px.line(sensitivity_df, x="Valor", y=["Call (COP/USD)", "Put (COP/USD)"], markers=True,
                        title=f"Sensibilidad de primas frente a {selected_label}")
        chart.update_layout(template="plotly_white", yaxis_title="Prima (COP/USD)")
        if variable in {"sigma", "rd", "rf"}:
            chart.update_xaxes(tickformat=".1%")
        elif variable == "horizon_days":
            chart.update_xaxes(title="Días al vencimiento")
        _chart(chart, use_container_width=True)
        st.dataframe(sensitivity_df, use_container_width=True, hide_index=True)

        _show_section_head("Griegas de las opciones FX", "Sensibilidades locales", "Se reportan Delta, Gamma, Vega, Theta y Rho para complementar la lectura de sensibilidad y reforzar la profundidad técnica del proyecto.")
        if q.sigma > 0:
            greeks_df = garman_kohlhagen_greeks(q.spot, q.strike, q.sigma,
                                                q.rd_continuous, q.rf_continuous,
                                                q.horizon_days)
            greeks_df["ID valoración Q"] = q_result.metadata.run_id
            st.caption("Delta y Gamma miden sensibilidad al spot; Vega a un punto porcentual de volatilidad; Theta por día calendario; Rho a un punto porcentual de cada tasa.")
            st.dataframe(greeks_df, use_container_width=True, hide_index=True)
            st.info("Las griegas son sensibilidades locales bajo Garman-Kohlhagen. Para cambios grandes de mercado se recomienda revalorar la opción, no extrapolar linealmente las griegas.")
        else:
            greeks_df = pd.DataFrame()
            st.warning("No se calculan griegas cuando la volatilidad es cero; las derivadas no son estables en el caso determinista.")

    with tab_strikes:
        _show_section_head("Diferentes strikes", "Comparación operativa por precio de ejercicio", "Permite recorrer un rango de strikes y observar cómo cambian prima, dispersión y riesgo extremo para comprador y vendedor.")
        operation_label = st.selectbox("Operación", ["Comprador de dólares (Call)", "Vendedor de dólares (Put)"], key="advanced_strike_operation")
        operation = "buyer" if operation_label.startswith("Comprador") else "seller"
        c1, c2, c3 = st.columns(3)
        low_pct = c1.slider("Strike mínimo (% del spot)", 70, 100, 90, 1)
        high_pct = c2.slider("Strike máximo (% del spot)", 100, 130, 110, 1)
        count = c3.selectbox("Número de strikes", [5, 7, 9, 11], index=2)
        if low_pct >= high_pct:
            st.error("El strike mínimo debe ser inferior al máximo.")
            strikes_df = pd.DataFrame()
        else:
            strikes = np.linspace(spot * low_pct / 100, spot * high_pct / 100, int(count))
            terminal_p = source.coverage_terminal(days)
            strikes_df = strike_comparison(
                terminal_p, spot=spot, sigma=q.sigma,
                rd=rd, rf=rf, horizon_days=days, notional_usd=notional,
                coverage_ratio=ratio, operation=operation, strikes=strikes,
                source_run_id=source.metadata.run_id, confidence=confidence_value,
                capitalize_premium=bundle.buyer.config.capitalize_premium,
            )
            strikes_df["ID valoración Q"] = q_result.metadata.run_id
            strikes_export_df = build_strike_comparison_export(
                terminal_p, spot=spot, sigma=q.sigma, rd=rd, rf=rf,
                horizon_days=days, notional_usd=notional, coverage_ratio=ratio,
                strikes=strikes, source_run_id=source.metadata.run_id,
                valuation_run_id=q_result.metadata.run_id, confidence=confidence_value,
                capitalize_premium=bundle.buyer.config.capitalize_premium,
            )
            st.caption("La tabla en pantalla muestra la operación seleccionada. El Excel avanzado exporta ambas operaciones (Call comprador y Put vendedor), revaloradas bajo Q y liquidadas sobre los mismos escenarios históricos P.")
            st.dataframe(strikes_df, use_container_width=True, hide_index=True)
            c1, c2 = st.columns(2)
            with c1:
                premium_fig = px.line(strikes_df, x="Strike (COP/USD)", y="Prima inicial (COP/USD)",
                                      markers=True, title="Prima según el strike")
                premium_fig.update_layout(template="plotly_white")
                _chart(premium_fig, use_container_width=True)
            with c2:
                risk_fig = px.line(strikes_df, x="Strike (COP/USD)", y="Desviación estándar (COP)",
                                   markers=True, title="Dispersión del resultado según el strike")
                risk_fig.update_layout(template="plotly_white")
                _chart(risk_fig, use_container_width=True)
            st.write("El techo/piso de la operación completa se informa únicamente con cobertura del 100 %. Para cobertura parcial se muestra la tasa límite de la fracción cubierta. VaR/CVaR usan el nivel de confianza seleccionado y las primas respetan la convención de capitalización del módulo de cobertura.")

    if 'strikes_df' in locals() and not strikes_df.empty:
        if q.sigma > 0:
            greeks_df = garman_kohlhagen_greeks(q.spot, q.strike, q.sigma, q.rd_continuous, q.rf_continuous, q.horizon_days)
            greeks_df["ID valoración Q"] = q_result.metadata.run_id
        else:
            greeks_df = pd.DataFrame()
        excel_bytes = advanced_excel(
            forward_scenarios=forward_df, risk_table=risk_df,
            sensitivity=sensitivity_export_df, greeks=greeks_df,
            strikes=strikes_export_df, parameters=params_df,
        )
        st.download_button(
            "Descargar informe avanzado completo (Excel)", excel_bytes,
            "analisis_avanzado_TRM.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary"
        )


def _show_exports():
    _show_header(
        "Exportaciones",
        "Un centro de salida limpio y coherente para descargar escenarios, reportes y paquetes de resultados generados durante la sesión web.",
        eyebrow="ENTREGABLES Y TRAZABILIDAD",
        chips=["Excel", "CSV", "ZIP de sesión", "Resultados locales"],
    )
    p = st.session_state.get("p_result")
    q = st.session_state.get("q_result")
    valuation = st.session_state.get("q_valuation")
    coverage = st.session_state.get("coverage_bundle")
    _show_section_head("Resultados disponibles", "Estado de cada componente", "Los archivos se construyen en el servidor a partir de los resultados vigentes de esta sesión.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Simulación P", "Disponible" if p is not None and _result_is_current_p() else "Sin resultado vigente")
    c2.metric("Valoración Q", "Disponible" if q is not None and valuation is not None else "Sin resultado")
    c3.metric("Cobertura", "Disponible" if coverage is not None else "Sin resultado")
    if p is not None and _result_is_current_p():
        st.download_button("Excel · Simulación TRM", simulation_excel(p), "modulo1_simulacion_TRM.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if q is not None and valuation is not None:
        st.download_button("Excel · Valoración de opciones", option_excel(q, valuation), "modulo2_valoracion_opciones.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if coverage is not None and p is not None and coverage.buyer.source_run_id == p.metadata.run_id:
        st.download_button("Excel · Cobertura cambiaria", coverage_excel(coverage), "modulo3_cobertura_cambiaria.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if any(x is not None for x in (p, q, coverage)):
        package = results_zip(simulation=p if _result_is_current_p() else None,
                              option_result=q, valuation=valuation, coverage=coverage)
        st.download_button("Descargar paquete ZIP de resultados de la sesión", package,
                           "resultados_TRM_sesion.zip", mime="application/zip", type="primary")
    else:
        st.info("Ejecuta al menos uno de los módulos para habilitar las exportaciones.")


# Estado de sesión y carga de fuente de datos.
for key, default in (("p_result", None), ("q_result", None), ("q_valuation", None),
                     ("coverage_bundle", None), ("coverage_signature", None), ("data_token", None),
                     ("effective_params", None), ("daily_data", None), ("estimated_params", None)):
    if key not in st.session_state:
        st.session_state[key] = default


# Las versiones exclusivamente visuales conservan la sesión; la migración antigua invalida Q y cobertura.
if st.session_state.get("_app_build_version") not in (APP_VERSION, "1.1.3", "1.1.2", "1.1.1", "1.1.0", "1.0.0"):
    st.session_state["q_result"] = None
    st.session_state["q_valuation"] = None
    st.session_state["coverage_bundle"] = None
    st.session_state["coverage_signature"] = None
st.session_state["_app_build_version"] = APP_VERSION

with st.sidebar:
    st.html('<div class="brand-lockup"><div class="fx-brand-mark" aria-hidden="true">FX</div><div><div class="brand">FX<span>Compass</span></div><div class="brand-sub">Laboratorio de riesgo cambiario</div></div></div>')
    st.html(f'<div class="nav-version">USD/COP · v{APP_VERSION}</div>')
    page = _render_sidebar_navigation()
    sidebar_status = st.empty()
    st.html('<div class="nav-data-divider"><div class="nav-heading">FUENTE DE DATOS</div><p>Base incluida por defecto. Puedes cargar otra serie.</p></div>')
    st.file_uploader(
        "Cargar Excel histórico alternativo", type=["xlsx"], key="uploaded_trm",
        help="El archivo debe contener una serie diaria con fecha y TRM, o vigencias oficiales desde/hasta."
    )
    uploaded = st.session_state.get("uploaded_trm")
    if uploaded is not None:
        try:
            book = pd.ExcelFile(BytesIO(uploaded.getvalue()), engine="openpyxl")
            st.selectbox("Hoja del archivo", book.sheet_names, key="upload_sheet")
        except Exception as exc:
            st.error(f"Excel inválido: {exc}")

try:
    daily, historical_params = _load_source_data()
except Exception as exc:
    st.error(f"No se pudo cargar la serie histórica: {exc}")
    st.stop()

if page == "Inicio":
    _show_home(daily, historical_params)
elif page == "Datos & calibración":
    _show_data(daily, historical_params)
elif page == "Simulación TRM":
    _show_module1()
elif page == "Opciones FX":
    _show_module2()
elif page == "Cobertura":
    _show_module3()
elif page == "Laboratorio avanzado":
    _show_advanced()
else:
    _show_exports()

with sidebar_status.container():
    st.html('<div class="nav-offline"><span></span> Edición web · En línea</div>')
    if st.session_state.get("p_result") is not None:
        st.caption(f"ID P activo: {st.session_state.p_result.metadata.run_id[:12]}")
    if st.session_state.get("q_result") is not None:
        st.caption(f"ID Q activo: {st.session_state.q_result.metadata.run_id[:12]}")
