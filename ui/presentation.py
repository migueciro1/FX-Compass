"""Capa visual FX Compass. No modifica motores ni resultados financieros."""
import numpy as np
import plotly.graph_objects as go

PALETTE = ['#126A78', '#405C9B', '#795A89', '#A36827', '#367766', '#64748B']

CSS = '''<style>
:root {
  --bg-0: #07131f;
  --bg-1: #0b1f33;
  --bg-2: #102a43;
  --panel: rgba(255,255,255,0.78);
  --panel-strong: rgba(255,255,255,0.92);
  --line: rgba(151, 176, 203, 0.38);
  --shadow: 0 20px 60px rgba(7, 19, 31, 0.18);
  --shadow-soft: 0 14px 36px rgba(7, 19, 31, 0.10);
  --text: #0d2239;
  --muted: #51657d;
  --accent: #22c1c3;
  --accent-2: #2f80ed;
  --accent-3: #8b5cf6;
  --success: #0f9d78;
  --warn: #f59e0b;
  --radius-xl: 30px;
  --radius-lg: 22px;
  --radius-md: 16px;
}

html, body, [class*="css"]  {
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}

.stApp {
  background:
    radial-gradient(circle at 12% 14%, rgba(34, 193, 195, 0.16), transparent 24%),
    radial-gradient(circle at 84% 18%, rgba(47, 128, 237, 0.14), transparent 26%),
    radial-gradient(circle at 78% 82%, rgba(139, 92, 246, 0.12), transparent 22%),
    linear-gradient(180deg, #f8fbff 0%, #eef4fb 48%, #edf4fb 100%);
  color: var(--text);
}

[data-testid="stAppViewContainer"] {
  background: transparent;
}

[data-testid="stHeader"] {
  background: rgba(248, 251, 255, 0.72);
  backdrop-filter: blur(12px);
}

.block-container {
  padding-top: 4.25rem;
  padding-bottom: 3.5rem;
  max-width: 1460px;
}

/* Solo se anima la cabecera al cambiar de vista, no cada control. */
.fx-enter-a { animation: fxEnterA .28s ease-out both; }
.fx-enter-b { animation: fxEnterB .28s ease-out both; }
@keyframes fxEnterA { from {opacity:.35; transform:translateY(7px);} to {opacity:1; transform:translateY(0);} }
@keyframes fxEnterB { from {opacity:.35; transform:translateY(7px);} to {opacity:1; transform:translateY(0);} }

[data-testid="stSidebar"] {
  background:
    radial-gradient(circle at top right, rgba(34, 193, 195, 0.16), transparent 28%),
    linear-gradient(180deg, rgba(255,255,255,0.95) 0%, rgba(244,248,253,0.98) 100%);
  border-right: 1px solid rgba(151, 176, 203, 0.32);
  box-shadow: inset -1px 0 0 rgba(255,255,255,0.65);
}

[data-testid="stSidebar"] .block-container {
  padding-top: 1.35rem;
}

.brand {
  font-size: 1.68rem;
  font-weight: 900;
  letter-spacing: -0.06em;
  color: #081c2f;
}
.brand span {
  background: linear-gradient(135deg, var(--accent-2), var(--accent));
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.brand-sub {
  font-size: .72rem;
  letter-spacing: .16em;
  text-transform: uppercase;
  color: #5a7088;
  font-weight: 700;
  margin-top: .2rem;
}

/* Navegación de ancho completo, con controles nativos accesibles. */
.brand-lockup { display:flex; align-items:center; gap:.7rem; min-width:0; }
.fx-brand-mark { flex:none; width:40px; height:40px; display:grid; place-items:center; border-radius:12px; background:linear-gradient(145deg,#102a43,#0e7490); color:#fff; font-weight:900; font-size:1rem; font-style:italic; letter-spacing:-.07em; }
.brand-lockup .brand { font-size:1.42rem; line-height:1.1; }
.brand-lockup .brand-sub { font-size:.61rem; letter-spacing:.09em; line-height:1.5; }
.nav-version { font-size:.74rem; color:#51657d; margin:.3rem 0 .9rem; }
.nav-heading { font-size:.68rem; font-weight:800; letter-spacing:.13em; color:#52677f; margin:.3rem 0 .25rem; }
[data-testid="stSidebar"] .stButton { width:100%; }
[data-testid="stSidebar"] .stButton button { width:100%; min-height:44px; text-align:left; justify-content:flex-start; border-radius:12px; padding:.72rem .85rem; font-size:.92rem; font-weight:700; box-shadow:none; background:rgba(255,255,255,.62); color:#183a51; border:1px solid #d8e4ed; transition:background .18s ease, border-color .18s ease, box-shadow .18s ease; }
[data-testid="stSidebar"] .stButton button p { text-align:left; font-weight:700; }
[data-testid="stSidebar"] .stButton button:hover { background:#e5f3f8; color:#0b5676; border-color:#92c6d2; transform:none; box-shadow:none; }
[data-testid="stSidebar"] .stButton button[kind="primary"], [data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"] { background:linear-gradient(110deg,#102a43,#155d77); color:#fff; border-color:#155d77; box-shadow:0 4px 12px #123b5225; }
[data-testid="stSidebar"] .stButton button[kind="primary"] p, [data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"] p { color:#fff; }
[data-testid="stSidebar"] .stButton button:focus-visible { outline:2px solid #0e7490; outline-offset:2px; }
.nav-offline { display:flex; gap:.5rem; align-items:center; color:#486278; font-size:.75rem; margin:.7rem 0 .25rem; }
.nav-offline span { width:8px; height:8px; border-radius:50%; background:#0f9d78; flex:none; }
.nav-data-divider { margin-top:.65rem; padding-top:.85rem; border-top:1px solid #d5e1ec; }
.nav-data-divider p { color:#51657d; font-size:.74rem; line-height:1.5; margin:.2rem 0 .15rem; }
[data-testid="stSidebar"] [data-testid="stFileUploader"] { margin-top:.15rem; }

.hero-shell {
  position: relative;
  overflow: hidden;
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(95px, .23fr); align-items:center;
  gap: 1rem;
  padding: 1.8rem 1.85rem;
  border-radius: var(--radius-xl);
  margin-bottom: 1.25rem;
  background:
    linear-gradient(135deg, rgba(10, 24, 39, 0.96) 0%, rgba(13, 39, 64, 0.94) 28%, rgba(20, 70, 93, 0.92) 70%, rgba(33, 193, 195, 0.82) 100%),
    radial-gradient(circle at right top, rgba(255,255,255,0.10), transparent 36%);
  color: #fff;
  box-shadow: 0 24px 80px rgba(7, 19, 31, 0.22);
}

.hero-shell::before {
  content: "";
  position: absolute;
  inset: 0;
  background:
    linear-gradient(90deg, rgba(255,255,255,0.07) 1px, transparent 1px),
    linear-gradient(rgba(255,255,255,0.06) 1px, transparent 1px);
  background-size: 24px 24px;
  mask-image: linear-gradient(135deg, rgba(0,0,0,0.2), rgba(0,0,0,0.8));
  opacity: .20;
  pointer-events: none;
}

.hero-copy, .hero-art {
  position: relative;
  z-index: 1;
}

.eyebrow {
  display: inline-flex;
  align-items: center;
  gap: .5rem;
  font-size: .72rem;
  font-weight: 800;
  letter-spacing: .18em;
  text-transform: uppercase;
  color: #8ef5ea;
  margin-bottom: .55rem;
}

.hero-shell h1 {
  font-size: clamp(1.9rem, 3vw, 2.9rem);
  line-height: 1.03;
  letter-spacing: -0.055em;
  margin: 0 0 .8rem 0;
  color: #ffffff;
}

.hero-shell h1 .hero-icon {
  margin-right: .48rem;
  filter: drop-shadow(0 6px 16px rgba(0,0,0,.28));
}

.hero-shell p {
  margin: 0;
  font-size: 1rem;
  line-height: 1.65;
  color: rgba(234, 244, 253, .92);
  max-width: 860px;
}

.hero-chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: .55rem;
  margin-top: 1rem;
}

.hero-chip {
  padding: .42rem .74rem;
  border-radius: 999px;
  background: rgba(255,255,255,.10);
  border: 1px solid rgba(255,255,255,.18);
  color: #ecfbff;
  font-size: .79rem;
  font-weight: 700;
  backdrop-filter: blur(10px);
}

/* Isotipo tipográfico estático: sin brújula, radar o giro permanente. */
.hero-art { display:flex; align-items:center; justify-content:center; min-height:0; }
.fx-hero-mark { position:relative; display:grid; place-items:center; width:clamp(84px,11vw,150px); aspect-ratio:1; border-radius:26%; border:1px solid rgba(255,255,255,.24); background:linear-gradient(145deg,rgba(255,255,255,.12),rgba(255,255,255,.025)); overflow:hidden; }
.fx-mark-letter { font-size:clamp(2rem,4.3vw,4.2rem); font-weight:900; letter-spacing:-.10em; font-style:italic; color:#f2ffff; z-index:1; transform:translate(-4%,0); }
.fx-mark-slash { position:absolute; width:9%; height:140%; top:-20%; right:16%; transform:rotate(29deg); background:rgba(142,245,234,.18); }
.fx-mark-slash-small { right:2%; width:3%; background:rgba(142,245,234,.35); }

.section-head {
  position: relative;
  padding: 1rem 1.15rem 1rem 1.15rem;
  margin: .25rem 0 1rem 0;
  border-radius: 22px;
  border: 1px solid rgba(151,176,203,.26);
  background: linear-gradient(180deg, rgba(255,255,255,.92) 0%, rgba(250,252,255,.82) 100%);
  backdrop-filter: blur(12px);
  box-shadow: var(--shadow-soft);
}

.section-pill {
  display: inline-flex;
  align-items: center;
  gap: .5rem;
  padding: .42rem .75rem;
  border-radius: 999px;
  background: rgba(34,193,195,.10);
  border: 1px solid rgba(34,193,195,.16);
  color: #0b5676;
  font-weight: 800;
  font-size: .78rem;
  text-transform: uppercase;
  letter-spacing: .1em;
}

.section-title {
  font-size: 1.48rem;
  letter-spacing: -.04em;
  color: #0b2037;
  font-weight: 850;
  margin: .75rem 0 .28rem 0;
}
.section-subtitle {
  margin: 0;
  color: var(--muted);
  line-height: 1.6;
}

.note-card {
  padding: .95rem 1rem;
  border-radius: 16px;
  border: 1px solid rgba(34,193,195,.14);
  background: linear-gradient(180deg, rgba(235,251,251,.96), rgba(244,252,255,.88));
  color: #18445e;
  margin: .5rem 0 1rem 0;
}
.note-card strong { color: #0a2d4d; }

.route-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 1rem;
  margin-top: .55rem;
}

.route-card {
  position: relative;
  overflow: hidden;
  padding: 1.1rem;
  border-radius: 22px;
  background: linear-gradient(180deg, rgba(255,255,255,.92), rgba(248,251,255,.80));
  border: 1px solid rgba(151,176,203,.28);
  box-shadow: var(--shadow-soft);
  transition: transform .24s ease, box-shadow .24s ease, border-color .24s ease;
  min-height: 205px;
  box-sizing: border-box;
  display: flex;
  flex-direction: column;
}
.route-card:hover { transform: translateY(-3px); box-shadow: 0 16px 40px rgba(7,19,31,.14); border-color: rgba(47,128,237,.24); }
.route-card::after {
  content: "";
  position: absolute;
  width: 150px;
  height: 150px;
  right: -48px;
  top: -48px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(34,193,195,.18) 0%, rgba(34,193,195,0) 70%);
}
.route-icon { font-size: 1.45rem; margin-bottom: .8rem; display: inline-flex; }
.route-title { font-size: 1.12rem; font-weight: 800; color: #0b2037; margin-bottom: .32rem; }
.route-desc { font-size: .88rem; line-height: 1.55; color: var(--muted); }
.route-tag, .module-status {
  display: inline-flex;
  align-items: center;
  gap: .35rem;
  margin-top: .8rem;
  padding: .36rem .62rem;
  border-radius: 999px;
  font-size: .76rem;
  font-weight: 800;
}
.route-card .route-tag { align-self: flex-start; margin-top: auto; }
.route-card .route-desc { margin-bottom: .85rem; }
.route-tag.ready, .module-status.ready { background: rgba(15,157,120,.10); color: #097355; }
.route-tag.wait, .module-status.wait { background: rgba(100,116,139,.12); color: #50657d; }

.mosaic-card {
  position: relative;
  overflow: hidden;
  padding: 1.2rem;
  border-radius: 24px;
  background: linear-gradient(180deg, rgba(255,255,255,.94), rgba(249,252,255,.84));
  border: 1px solid rgba(151,176,203,.26);
  box-shadow: var(--shadow-soft);
}

.mosaic-card h4 {
  margin: 0 0 .35rem 0;
  font-size: 1.05rem;
  color: #0b2037;
  letter-spacing: -.03em;
}
.mosaic-card p, .mosaic-card li {
  color: var(--muted);
  line-height: 1.58;
}
.mosaic-list { list-style: none; padding: 0; margin: .6rem 0 0 0; }
.mosaic-list li { margin-bottom: .45rem; }
.mosaic-list li strong { color: #0b2037; }

[data-testid="stMetric"] {
  background: linear-gradient(180deg, rgba(255,255,255,.95), rgba(249,252,255,.82));
  border: 1px solid rgba(151,176,203,.28);
  border-radius: 22px;
  padding: .95rem 1rem;
  box-shadow: var(--shadow-soft);
  transition: transform .22s ease, box-shadow .22s ease;
}
[data-testid="stMetric"]:hover {
  transform: translateY(-2px);
  box-shadow: 0 16px 34px rgba(7,19,31,.12);
}
[data-testid="stMetricLabel"] {
  color: #50657d;
  font-weight: 650;
}
[data-testid="stMetricValue"] {
  font-size: clamp(1.3rem, 1.9vw, 1.95rem);
  letter-spacing: -0.05em;
  color: #0b2037;
}

[data-testid="stForm"] {
  background: linear-gradient(180deg, rgba(255,255,255,.94), rgba(248,251,255,.84));
  border: 1px solid rgba(151,176,203,.26);
  border-radius: 24px;
  padding: 1.15rem;
  box-shadow: var(--shadow-soft);
}

[data-testid="stDataFrame"], [data-testid="stTable"] {
  border-radius: 20px;
  overflow: hidden;
  box-shadow: var(--shadow-soft);
  border: 1px solid rgba(151,176,203,.24);
  background: rgba(255,255,255,.9);
}

[data-testid="stPlotlyChart"] {
  background: linear-gradient(180deg, rgba(255,255,255,.95), rgba(250,252,255,.84));
  border: 1px solid rgba(151,176,203,.24);
  border-radius: 24px;
  padding: .55rem;
  box-shadow: var(--shadow-soft);
  transition: transform .22s ease, box-shadow .22s ease;
}
[data-testid="stPlotlyChart"]:hover {
  transform: translateY(-2px);
  box-shadow: 0 16px 34px rgba(7,19,31,.12);
}

.stButton button, .stDownloadButton button {
  border-radius: 16px;
  border: 1px solid rgba(20, 80, 120, .10);
  background: linear-gradient(135deg, #0e7490 0%, #22c1c3 100%);
  color: white;
  font-weight: 800;
  padding: .6rem 1rem;
  box-shadow: 0 14px 28px rgba(14,116,144,.18);
  transition: transform .22s ease, box-shadow .22s ease, filter .22s ease;
}
.stButton button:hover, .stDownloadButton button:hover {
  transform: translateY(-2px);
  box-shadow: 0 16px 34px rgba(14,116,144,.22);
  filter: saturate(1.05);
}

button[kind="secondary"] {
  background: linear-gradient(180deg, rgba(255,255,255,.96), rgba(244,248,253,.9));
  color: #0b2037;
}

.stTabs [data-baseweb="tab-list"] {
  gap: .55rem;
  padding: .25rem;
  background: rgba(255,255,255,.58);
  border: 1px solid rgba(151,176,203,.22);
  border-radius: 20px;
  width: fit-content;
}
.stTabs [data-baseweb="tab"] {
  padding: .68rem .95rem;
  border-radius: 14px;
  font-weight: 750;
  transition: all .22s ease;
}
.stTabs [aria-selected="true"] {
  background: linear-gradient(135deg, rgba(47,128,237,.16), rgba(34,193,195,.16));
  color: #0b2037;
}

div[data-baseweb="select"] > div, .stSlider > div[data-baseweb="slider"] {
  border-radius: 14px;
}

.stAlert {
  border-radius: 18px;
  box-shadow: var(--shadow-soft);
}

.section-note {
  padding: .95rem 1rem;
  border-left: 4px solid #22c1c3;
  background: linear-gradient(180deg, rgba(234, 252, 251, .95), rgba(244, 251, 255, .88));
  border-radius: 16px;
  margin: .5rem 0 1rem;
  color: #18445e;
  border-top: 1px solid rgba(34,193,195,.14);
  border-right: 1px solid rgba(34,193,195,.14);
  border-bottom: 1px solid rgba(34,193,195,.14);
}

code {
  background: rgba(9,30,66,.08);
  border-radius: 8px;
  padding: .15rem .35rem;
}

.small-muted {
  color: var(--muted);
  font-size: .86rem;
}

@media (max-width: 1100px) {
  .hero-shell { grid-template-columns: minmax(0,1fr) 95px; }
  .route-grid { grid-template-columns: 1fr; }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}

@media (max-width: 768px) {
  .route-card { min-height: 0; }
  .route-card .route-tag { margin-top: .45rem; }
  .block-container { padding-top: 3.7rem; }
  .hero-shell { grid-template-columns: 1fr; padding: 1.35rem; border-radius: 24px; }
  .hero-art { display: none; }
  [data-testid="stMetricValue"] { font-size: 1.28rem; }
}

[data-testid="stMain"] { background:transparent; }
/* Mineral edition: dark architectural frame, light analytical workspace. */
.stApp {
  --frame-0: #102a3d;
  --frame-1: #20596b;
  --canvas-a: #cedfe7;
  --canvas-b: #e6efea;
  --hero-a: #0c2237;
  --hero-b: #155d6a;
  --hero-c: #247b77;
  --chapter: #14666c;
  --chapter-soft: #dcece9;
  background:
    repeating-linear-gradient(115deg, transparent 0 58px, rgba(209,241,239,.055) 59px 60px, transparent 61px 120px),
    radial-gradient(ellipse at 92% 5%, var(--frame-1) 0%, transparent 54%),
    linear-gradient(140deg, #091b2b 0%, var(--frame-0) 48%, #1c4c58 100%);
  background-attachment: fixed;
}
/* Las páginas conservan la misma identidad, pero cada área tiene su propio acento. */
.stApp:has(.hero-shell[data-view="data"]) { --frame-1:#346b88; --canvas-a:#ccdeea; --canvas-b:#e8edf2; --hero-b:#255678; --hero-c:#356b8d; --chapter:#285b7d; --chapter-soft:#dbe9f2; }
.stApp:has(.hero-shell[data-view="simulation"]) { --frame-1:#326b83; --canvas-a:#c5dbe5; --canvas-b:#e4edf3; --hero-b:#164f73; --hero-c:#236c87; --chapter:#215d84; --chapter-soft:#d9eaf3; }
.stApp:has(.hero-shell[data-view="options"]) { --frame-0:#252d4c; --frame-1:#535d87; --canvas-a:#d5dceb; --canvas-b:#e9edf3; --hero-a:#202a43; --hero-b:#404d75; --hero-c:#5b6189; --chapter:#414f80; --chapter-soft:#e0e4f1; }
.stApp:has(.hero-shell[data-view="hedge"]) { --frame-0:#173d3e; --frame-1:#306e65; --canvas-a:#cadfd6; --canvas-b:#e9eee7; --hero-a:#102d35; --hero-b:#225d55; --hero-c:#38786a; --chapter:#26685c; --chapter-soft:#dcebe3; }
.stApp:has(.hero-shell[data-view="lab"]) { --frame-0:#272d47; --frame-1:#655777; --canvas-a:#d8d9e6; --canvas-b:#efebef; --hero-a:#232841; --hero-b:#4c466e; --hero-c:#6b587b; --chapter:#594776; --chapter-soft:#e8e2ef; }
.stApp:has(.hero-shell[data-view="export"]) { --frame-1:#696244; --canvas-a:#dddccf; --canvas-b:#edf0e7; --hero-a:#243036; --hero-b:#4a574e; --hero-c:#6b6c4c; --chapter:#545e46; --chapter-soft:#e5e9dc; }
[data-testid="stHeader"] { background:#e7eef0; backdrop-filter:none; border-bottom:1px solid #b9ccd1; }
[data-testid="stMainBlockContainer"], [data-testid="stMain"] .block-container, main .block-container {
  width:calc(100% - 3.2rem);
  max-width:1460px;
  margin:4.45rem auto 2.2rem;
  padding:1.45rem 1.65rem 2.4rem;
  box-sizing:border-box;
  border:1px solid rgba(235,248,246,.68);
  border-radius:26px;
  background:
    radial-gradient(ellipse at 94% 5%, rgba(255,255,255,.34) 0%, transparent 37%),
    linear-gradient(125deg,var(--canvas-a) 0%,var(--canvas-b) 60%,#dbe6e9 100%);
  box-shadow:0 18px 65px #030c1940;
  color:#0d2239;
}
/* Keep the full-width navigation, now set in a deep slate sidebar. */
[data-testid="stSidebar"] {
  background:linear-gradient(165deg,#0b2233 0%,#132f43 62%,#173d46 100%);
  border-right:1px solid #40636d;
  box-shadow:none;
  color:#eaf3f7;
}
[data-testid="stSidebar"] .brand { color:#f5fafb; }
[data-testid="stSidebar"] .brand span { background:none; -webkit-text-fill-color:#8fe0d8; color:#8fe0d8; }
[data-testid="stSidebar"] .brand-sub, [data-testid="stSidebar"] .nav-version,
[data-testid="stSidebar"] .nav-heading, [data-testid="stSidebar"] .nav-offline,
[data-testid="stSidebar"] .nav-data-divider p { color:#b8cbd5; }
[data-testid="stSidebar"] .fx-brand-mark { background:#d4efeb; color:#11394a; border-radius:10px; }
[data-testid="stSidebar"] .stButton button { background:#19374a; color:#eaf2f6; border:1px solid #355364; }
[data-testid="stSidebar"] .stButton button p { color:inherit; }
[data-testid="stSidebar"] .stButton button:hover { background:#284c5b; color:#fff; border-color:#6d969a; }
[data-testid="stSidebar"] .stButton button[kind="primary"], [data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"] {
  background:linear-gradient(100deg,#195c6a,#236b73); color:#fff; border:1px solid #79bab9;
  box-shadow:inset 3px 0 0 #a2e5d7,0 4px 14px #020e1b35;
}
[data-testid="stSidebar"] .stButton button:focus-visible { outline:2px solid #a2e5d7; }
[data-testid="stSidebar"] .nav-data-divider { border-top-color:#456471; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color:#d7e6ec; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] { background:#e0e9ed; border:1px solid #7997a1; color:#143346; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] p,
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small { color:#28485b; }
[data-testid="stSidebar"] [data-testid="stFileUploaderFileName"],
[data-testid="stSidebar"] [data-testid="stFileUploaderFileData"] { color:#e5f1f3; }
[data-testid="stSidebar"] [data-testid="stFileUploaderFileData"] small { color:#c1d4dd; }
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button { color:#e7f1f4; }
.hero-shell {
  background:linear-gradient(118deg,var(--hero-a) 0%,var(--hero-b) 69%,var(--hero-c) 100%);
  border-radius:20px; border:1px solid #ffffff22;
  padding:1.8rem 1.85rem; margin-bottom:.8rem;
  box-shadow:0 12px 34px #0a29333a;
}
.hero-shell::before {
  background:repeating-linear-gradient(130deg,transparent 0 32px,#ffffff15 33px 34px,transparent 35px 62px);
  mask-image:linear-gradient(90deg,transparent,#000);
  opacity:.85;
}
.hero-shell h1 { letter-spacing:-.045em; font-weight:760; }
.eyebrow { color:#bce9e1; letter-spacing:.17em; }
.hero-chip { background:#ffffff0c; border:1px solid #ffffff32; font-weight:600; }
.fx-hero-mark { background:linear-gradient(135deg,#ffffff19,#ffffff04); border-radius:18px; }
.section-head {
  border-radius:14px; border:1px solid #a8c2ca;
  border-left:4px solid var(--chapter); background:#f3f7f7;
  padding:.85rem 1.15rem; box-shadow:0 4px 14px #16313d12;
}
.section-pill { background:none; border:0; padding:0; color:var(--chapter); border-radius:0; letter-spacing:.13em; font-size:.69rem; }
.section-title { margin:.4rem 0 .25rem; font-weight:760; letter-spacing:-.035em; }
.route-card, .mosaic-card, [data-testid="stMetric"], [data-testid="stForm"], [data-testid="stPlotlyChart"] {
  background:#f8fafb; border:1px solid #afc5cd; border-radius:16px; box-shadow:0 5px 16px #102e3c14;
}
.route-card { border-top:3px solid var(--chapter); }
.route-card::after { background:radial-gradient(circle,var(--chapter-soft),transparent 72%); }
.route-icon { width:40px; height:40px; display:grid; place-items:center; border-radius:10px; color:var(--chapter); background:var(--chapter-soft); font-size:.92rem; font-weight:800; letter-spacing:-.035em; }
[data-testid="stMetricValue"] { font-weight:650; font-variant-numeric:tabular-nums; }
.note-card,.section-note { background:#f0f7f6; border-color:#b4d0cd; }
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"], [data-testid="stForm"] button[kind="primary"], button[data-testid="stBaseButton-primary"] {
  background:#165d69; border-color:#165d69; color:#fff;
}
.stButton button[kind="secondary"], .stDownloadButton button[kind="secondary"] { background:#f5f9fa; border-color:#b6cad1; color:#173749; box-shadow:0 3px 9px #102d3a10; }
[data-testid="stSidebar"] .stButton button[kind="secondary"] { background:#19374a; border-color:#355364; color:#eaf2f6; box-shadow:none; }
[data-testid="stSidebar"] .stButton button[kind="secondary"]:hover { background:#284c5b; border-color:#6d969a; color:#fff; }
@media(max-width:768px) {
  [data-testid="stMainBlockContainer"], [data-testid="stMain"] .block-container, main .block-container {
    width:calc(100% - 1rem); margin:3.9rem auto .8rem; padding:.8rem .8rem 1.5rem; border-radius:18px;
  }
  .hero-shell { padding:1.25rem; border-radius:16px; }
  .hero-shell h1 { font-size:1.9rem; }
  .stApp { background-attachment:scroll; }
}


.fx-credits {display:flex;align-items:center;gap:1.2rem;margin-top:2rem;padding:1.4rem 1.65rem;border-radius:16px;background:linear-gradient(120deg,#10283c,#174c54);color:#edf7f6;border:1px solid #477b81;box-shadow:0 8px 20px #10283c26;}
.fx-credits-mark {display:grid;place-items:center;flex:0 0 52px;width:52px;height:52px;border:1px solid #75b9ba;border-radius:12px;color:#9ce8de;font-weight:850;letter-spacing:-.06em;font-size:1.3rem;}
.fx-credits-label {font-size:.68rem;font-weight:750;letter-spacing:.16em;color:#a2ded9;margin-bottom:.45rem;}
.fx-credit-names {display:flex;flex-wrap:wrap;gap:.3rem 1.45rem;font-size:1.05rem;font-weight:750;line-height:1.45;color:#fff;}
.fx-credit-names span {overflow-wrap:anywhere;}
.fx-credits-main {min-width:0;}
.fx-credits-main p {margin:.45rem 0 0;font-size:.82rem;color:#c5dce1;}
@media(max-width:600px){.fx-credits{padding:1rem;gap:.8rem;align-items:flex-start}.fx-credit-names{flex-direction:column;gap:.3rem}.fx-credits-mark{flex-basis:40px;width:40px;height:40px;}}
</style>'''


def style_figure(fig):
    """Ajustes visuales sin cambiar los datos, leyendas ni unidades."""
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(247,250,253,0.92)',
        font=dict(family='Inter, Arial, sans-serif', color='#223b52', size=12),
        colorway=PALETTE,
        title_font=dict(size=18, color='#0b2037'),
        margin=dict(l=52, r=28, t=82, b=52),
        hoverlabel=dict(bgcolor='#0d2239', font_color='#ffffff'),
        legend=dict(bgcolor='rgba(255,255,255,0.0)')
    )
    fig.update_xaxes(gridcolor='#dfe8f2', zerolinecolor='#d7e1eb', automargin=True)
    fig.update_yaxes(gridcolor='#dfe8f2', zerolinecolor='#d7e1eb', automargin=True)
    return fig


def percentile_fan(result):
    """Envolventes empíricas diarias de P, no intervalos de confianza."""
    days = np.arange(result.config.horizon_days + 1)
    lo, q1, mid, q3, hi = np.percentile(result.paths, [5, 25, 50, 75, 95], axis=0)
    fig = go.Figure()
    for y, label, fill in [
        (lo, 'P5', None),
        (hi, 'P95', 'rgba(47,128,237,.11)'),
        (q1, 'P25', None),
        (q3, 'P75', 'rgba(34,193,195,.20)'),
    ]:
        fig.add_scatter(
            x=days,
            y=y,
            name=label,
            mode='lines',
            line=dict(color='#8fb9cd', width=1),
            fill='tonexty' if fill else None,
            fillcolor=fill,
            hovertemplate=f'{label}: %{{y:,.2f}} COP/USD<extra></extra>'
        )
    fig.add_scatter(x=days, y=mid, name='Mediana', mode='lines', line=dict(color='#0e7490', width=3))
    fig.update_layout(
        title='Mapa de incertidumbre · percentiles diarios',
        xaxis_title='Días calendario',
        yaxis_title='TRM (COP/USD)',
        height=420,
        hovermode='x unified',
        legend=dict(orientation='h', y=1.03, x=0)
    )
    return style_figure(fig)


def history_figure(daily):
    fig = go.Figure(
        go.Scatter(
            x=daily['fecha'], y=daily['trm'], mode='lines',
            line=dict(color='#0e7490', width=2.4), name='TRM histórica'
        )
    )
    fig.update_layout(
        title='Evolución histórica · USD/COP',
        height=410,
        xaxis_title='Fecha',
        yaxis_title='TRM (COP/USD)',
        hovermode='x unified',
        yaxis=dict(range=[float(daily.trm.min()) * .95, float(daily.trm.max()) * 1.05])
    )
    return style_figure(fig)
