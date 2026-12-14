"""Gráficos Plotly y exportaciones locales del módulo 1; independiente de UI."""
from dataclasses import asdict
from pathlib import Path
import csv
import json
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from .simulation import statistics, theoretical, mean_validation, save_result


def trajectory_figure(result, max_visible=100):
    n = min(max_visible, result.config.n_scenarios)
    days = np.arange(result.config.horizon_days + 1)
    fig = go.Figure()
    for i in range(n):
        fig.add_scatter(x=days, y=result.paths[i], mode='lines', line=dict(width=1, color='rgba(38,108,148,0.23)'), showlegend=False, name=f'Escenario {i+1}', hovertemplate='Día %{x}: %{y:,.2f} COP/USD<extra>%{fullData.name}</extra>')
    q5, q50, q95 = np.percentile(result.paths, [5,50,95], axis=0)
    for label, y, color, dash in [('P5', q5, '#B45309','dash'),('Mediana',q50,'#0F766E','solid'),('P95',q95,'#B45309','dash')]:
        fig.add_scatter(x=days, y=y, name=label, mode='lines', line=dict(color=color,width=2.3,dash=dash))
    fig.update_layout(template='plotly_white', title=f'Trayectorias TRM · {n:,} de {result.config.n_scenarios:,} visibles', xaxis_title='Días calendario desde el spot', yaxis_title='TRM (COP/USD)', height=520, legend=dict(orientation='h',y=-0.2))
    return fig


def histogram_figure(result):
    x = result.terminal; s = statistics(result)
    fig = go.Figure(go.Histogram(x=x, nbinsx=45, marker_color='#36769E', name='Escenarios', hovertemplate='TRM: %{x:,.2f}<br>Frecuencia: %{y}<extra></extra>'))
    for key, label, color in [('p5','P5','#B45309'),('median','Mediana','#0F766E'),('p95','P95','#B45309')]:
        fig.add_vline(x=s[key], line_dash='dash', line_color=color, annotation_text=f'{label}: {s[key]:,.2f}', annotation_position='top')
    fig.update_layout(template='plotly_white',title=f'Distribución al día {result.config.horizon_days} · {len(x):,} escenarios', xaxis_title='TRM terminal (COP/USD)',yaxis_title='Frecuencia',height=490,bargap=0.04)
    return fig


def export_report(result, directory):
    out=Path(directory); out.mkdir(parents=True,exist_ok=True)
    c=result.config; s=statistics(result); t=theoretical(c); v=mean_validation(result)
    with (out/'escenarios_terminales.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['escenario_id','trm_terminal_cop_usd']); w.writerows(enumerate(result.terminal,1))
    with (out/'trayectorias.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['escenario_id']+[f'dia_{d}' for d in range(c.horizon_days+1)])
        for i,row in enumerate(result.paths,1): w.writerow([i,*row])
    with (out/'estadisticos.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['indicador','monte_carlo_cop_usd','teorico_cop_usd','diferencia_cop_usd'])
        for k, val in s.items(): w.writerow([k,val,t.get(k,''),val-t[k] if k in t else ''])
    report={'config':asdict(c),'metadata':asdict(result.metadata),'statistics':s,'theoretical':t,'validation':v,'percentile_method':'linear','std_ddof':1,'days_per_year':365,'numpy_version':np.__version__}
    (out/'resumen.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    save_result(result,out/'simulacion.npz')
    a=trajectory_figure(result); b=histogram_figure(result)
    # JS incrustado una sola vez: no CDN ni conexión.
    html='<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>TRM · Módulo 1</title><style>body{font:16px system-ui;margin:32px auto;max-width:1100px;padding:0 20px;color:#19334b}small{color:#52677b}table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid #dce5ec;text-align:right}td:first-child,th:first-child{text-align:left}</style></head><body>'
    html+=f'<h1>Simulación histórica de la TRM</h1><p>Medida P · {c.horizon_days} días · {c.n_scenarios:,} escenarios · Semilla {c.seed}</p><p>Spot {c.spot:,.2f} COP/USD · μ {c.mu:.4%} · σ {c.sigma:.4%}</p>'
    html+=a.to_html(full_html=False,include_plotlyjs=True,config={'displaylogo':False,'responsive':True})+b.to_html(full_html=False,include_plotlyjs=False,config={'displaylogo':False,'responsive':True})
    labels={'mean':'Promedio','median':'Mediana','std':'Desviación estándar muestral','min':'Mínimo','max':'Máximo'}
    html+='<h2>Estadísticos terminales</h2><table><tr><th>Indicador</th><th>Monte Carlo (COP/USD)</th><th>Teórico (COP/USD)</th></tr>'
    for k,val in s.items(): html+=f'<tr><td>{labels.get(k,k.upper())}</td><td>{val:,.2f}</td><td>{format(t[k],",.2f") if k in t else "—"}</td></tr>'
    html+='</table><p><small>Los cuantiles de las trayectorias se calculan sobre todos los escenarios. El intervalo P5–P95 contiene aproximadamente el 90 % central de la distribución simulada, condicionado al modelo; no garantiza resultados futuros.</small></p></body></html>'
    (out/'graficos.html').write_text(html,encoding='utf-8')
    return report
