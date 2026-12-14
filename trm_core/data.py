"""Procesamiento local de TRM. No realiza consultas a internet."""
from dataclasses import dataclass, asdict
from pathlib import Path
import re
import unicodedata
import numpy as np
import pandas as pd
from .contracts import DAYS_PER_YEAR

SOURCE = 'https://www.datos.gov.co/resource/32sa-8pi3.json'

def _norm(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii','ignore').decode().lower()
    return re.sub(r'[^a-z0-9]', '', s)

def _col(df, names, required=True):
    matches = [c for c in df if _norm(c) in names]
    if len(matches) > 1: raise ValueError(f'Columnas ambiguas: {matches}')
    if not matches and required: raise ValueError(f'Falta columna: {sorted(names)}')
    return matches[0] if matches else None

def _dates(s):
    # ISO, fechas de Excel ya interpretadas y dd/mm/yyyy. No inferir seriales.
    if pd.api.types.is_numeric_dtype(s): raise ValueError('Formatee las fechas como fechas de Excel o ISO.')
    def parse(x):
        if pd.isna(x) or isinstance(x, (int,float)): raise ValueError('Fecha vacía o numérica inválida')
        if isinstance(x,str) and not re.match(r'^\d{4}-\d{2}-\d{2}',x):
            return pd.to_datetime(x, dayfirst=True, errors='raise').normalize()
        return pd.Timestamp(x).normalize()
    return pd.to_datetime(s.map(parse))

def _prices(s):
    if s.map(lambda x:isinstance(x,(bool,np.bool_))).any(): raise ValueError('Precio booleano inválido')
    # Exportación colombiana oficial: $3.507,07. No interpretar formatos ambiguos.
    def parse(x):
        if isinstance(x,str):
            x=x.strip()
            if re.fullmatch(r'\$?\s*(?:\d{1,3}(?:\.\d{3})+|\d+),\d+',x):
                return x.replace('$','').replace('.','').replace(',','.').strip()
        return x
    vals=pd.to_numeric(s.map(parse),errors='raise').astype(float)
    if not np.isfinite(vals).all() or (vals<=0).any(): raise ValueError('TRM debe ser positiva y finita; revise faltantes.')
    return vals

def read_excel(file, sheet_name=0):
    return pd.read_excel(file,sheet_name=sheet_name,engine='openpyxl')

def normalize_daily(df, start=None, end=None):
    """Acepta intervalos oficiales o serie diaria completa. No imputa huecos."""
    if df.empty: raise ValueError('Archivo vacío')
    val=_col(df,{'valor','trm','trmcopusd','precio','price','spot'})
    since=_col(df,{'vigenciadesde'},False); until=_col(df,{'vigenciahasta'},False)
    if bool(since)!=bool(until): raise ValueError('Se requieren ambas columnas de vigencia')
    p=_prices(df[val]); unit=_col(df,{'unidad'},False)
    if unit and not df[unit].astype(str).str.strip().str.upper().eq('COP').all(): raise ValueError('Unidad oficial debe ser COP')
    if since:
        raw=pd.DataFrame({'a':_dates(df[since]),'b':_dates(df[until]),'trm':p}).drop_duplicates()
        if (raw.b<raw.a).any(): raise ValueError('Intervalo invertido')
        pieces=[]
        lo=pd.Timestamp(start).normalize() if start is not None else raw.a.min()
        hi=pd.Timestamp(end).normalize() if end is not None else raw.b.max()
        for row in raw.itertuples(index=False):
            a=max(row.a,lo); b=min(row.b,hi)
            if a<=b: pieces.append(pd.DataFrame({'fecha':pd.date_range(a,b),'trm':row.trm}))
        if not pieces: raise ValueError('Sin datos en la ventana')
        out=pd.concat(pieces,ignore_index=True)
    else:
        day=_col(df,{'fecha','date','dia'})
        out=pd.DataFrame({'fecha':_dates(df[day]),'trm':p})
        lo=pd.Timestamp(start).normalize() if start is not None else out.fecha.min()
        hi=pd.Timestamp(end).normalize() if end is not None else out.fecha.max()
        out=out[out.fecha.between(lo,hi)]
    if lo>hi: raise ValueError('Ventana invertida')
    out=out.drop_duplicates()
    if out.fecha.duplicated().any(): raise ValueError('Precios incompatibles en una misma fecha')
    out=out.sort_values('fecha').reset_index(drop=True)
    expected=pd.date_range(lo,hi)
    if not pd.DatetimeIndex(out.fecha).equals(expected):
        missing=expected.difference(pd.DatetimeIndex(out.fecha))
        raise ValueError(f'Serie calendario incompleta: {len(missing)} fechas faltantes. Primeras: {list(missing[:5].date)}')
    if len(out)<3: raise ValueError('Se requieren al menos tres precios consecutivos')
    out['rendimiento_log']=np.log(out.trm/out.trm.shift())
    return out

@dataclass(frozen=True)
class HistoricalParameters:
    start: str
    end: str
    observations: int
    returns: int
    zero_returns: int
    days_per_year: int
    mean_daily: float
    std_daily: float
    sigma: float
    mu: float
    spot: float
    min_trm: float
    max_trm: float
    cumulative_return: float
    def to_dict(self): return asdict(self)

def estimate(daily):
    daily=normalize_daily(daily)
    r=daily.rendimiento_log.dropna(); m=float(r.mean()); s=float(r.std(ddof=1))
    sig=s*np.sqrt(DAYS_PER_YEAR); mu=DAYS_PER_YEAR*m+sig**2/2
    return HistoricalParameters(str(daily.fecha.iloc[0].date()),str(daily.fecha.iloc[-1].date()),len(daily),len(r),int((r==0).sum()),DAYS_PER_YEAR,m,s,float(sig),float(mu),float(daily.trm.iloc[-1]),float(daily.trm.min()),float(daily.trm.max()),float(daily.trm.iloc[-1]/daily.trm.iloc[0]-1))

def sensitivity(daily, windows=(30,90,365,730,1826)):
    rows=[]
    for days in windows:
        if len(daily)>=days+1:
            p=estimate(daily.tail(days+1)); rows.append({'window_days':days,**p.to_dict()})
    return pd.DataFrame(rows)
