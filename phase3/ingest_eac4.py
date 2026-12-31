"""Merge supported EAC4 NetCDF PM2.5 with ERA5: fail closed on gaps/unknown units."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np,pandas as pd
root=Path(__file__).resolve().parent;sys.path.insert(0,str(root.parent/'original/code'))
from scen import exposure

def merge(era,cams,out):
 import xarray as xr
 w=pd.read_csv(era);w['time_utc']=pd.to_datetime(w.time_utc,utc=True);w=w.set_index('time_utc').sort_index();
 if len(w)!=336 or w.index.has_duplicates or not (w.index.to_series().diff().dropna()==pd.Timedelta(hours=1)).all():raise ValueError('Expected complete contiguous 336-hour ERA5 episode')
 with xr.open_dataset(cams) as ds:
  var=next((v for v in ds.data_vars if v.lower() in ['pm2p5','pm2.5','pm25','particulate_matter_2.5um']),None)
  if var is None:raise ValueError('Identify PM2.5 variable explicitly')
  a=ds[var];lat=next((c for c in a.coords if c in ['latitude','lat']),None);lon=next((c for c in a.coords if c in ['longitude','lon']),None);time=next((c for c in a.coords if c in ['time','valid_time']),None)
  if not all([lat,lon,time]):raise ValueError('No supported spatial/time coordinate')
  if not (float(a[lat].min())<=28.6139<=float(a[lat].max()) and float(a[lon].min())<=77.209<=float(a[lon].max())):raise ValueError('Grid does not span Delhi study site')
  a=a.sel({lat:28.6139,lon:77.209},method='nearest').squeeze(drop=False);units=str(a.attrs.get('units','')).lower().replace(' ','').replace('**','^')
  factor={'kgm^-3':1e9,'kgm-3':1e9,'kg/m3':1e9,'kg/m^3':1e9,'ugm-3':1,'ug/m3':1,'µg/m³':1}.get(units)
  if factor is None:raise ValueError(f'Unknown PM2.5 mass-concentration units {units!r}')
  if a.ndim!=1 or a.dims[0]!=time:raise ValueError('Unexpected EAC4 dimensions')
  p=pd.Series(a.to_numpy()*factor,index=pd.to_datetime(a[time].values,utc=True)).sort_index();coords={lat:float(a[lat]),lon:float(a[lon])}
 if p.index.has_duplicates or not np.isfinite(p).all() or (p<0).any():raise ValueError('Invalid EAC4 data')
 if not (p.index.to_series().diff().dropna()==pd.Timedelta(hours=3)).all():raise ValueError('EAC4 must have complete 3-hour sampling')
 idx=w.index.union(p.index);pm=p.reindex(idx).interpolate(method='time',limit_area='inside').reindex(w.index)
 if pm.isna().any():raise ValueError('EAC4 must span ERA5 hours; supply the next day 00 UTC as well (no extrapolation)')
 T=w.T_C.to_numpy();Td=w.Td_C.to_numpy();RH=np.clip(100*np.exp(17.27*Td/(237.7+Td)-17.27*T/(237.7+T)),0,100);ws=w.wind_kmh.to_numpy()/3.6
 delta,ros,AT=exposure(dict(T=T,RH=RH,ws=ws,PM=pm.to_numpy(),O3=np.zeros(len(w))))
 w=w.assign(PM25_ug_m3=pm,RH_pct=RH,wind_ms=ws,AT_C=AT,dT_proxy_C=delta,ROS_heat_PM_only=ros);w.to_csv(out)
 meta=dict(input_ERA5_sha256=hashlib.sha256(Path(era).read_bytes()).hexdigest(),input_CAMS_sha256=hashlib.sha256(Path(cams).read_bytes()).hexdigest(),EAC4_grid=coords,source='User-supplied NetCDF; confirm EAC4 provenance from CDS/ADS receipt',ozone='Not included; zero hypothetical contribution',interpolation='Linear between 3-hour samples only',units='ug/m3');Path(out).with_suffix('.json').write_text(json.dumps(meta,indent=2));return w
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('era5_csv');p.add_argument('cams_netcdf');p.add_argument('output_csv');a=p.parse_args();merge(a.era5_csv,a.cams_netcdf,a.output_csv)

