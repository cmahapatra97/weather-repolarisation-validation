"""Data acquisition plan for public Copernicus datasets. Credentials remain local.
Data file downloads have NOT been completed. Use official CDS/ADS form to confirm
API request format before submission, and manually accept the dataset terms.
"""
from pathlib import Path
import os,json,datetime,hashlib
ROOT=Path(__file__).resolve().parent/'environment_data'
AREA=[29.50,76.50,27.75,78.25] # N,W,S,E; NCR regional box
EPISODES={'pre_monsoon_heat':('2024-05-20','2024-06-02'),'november_smog':('2024-11-10','2024-11-23')}
def requests_for_dates(start,end):
    days=[];d=datetime.date.fromisoformat(start)
    while d<=datetime.date.fromisoformat(end):days.append(d);d+=datetime.timedelta(days=1)
    req=[]
    for ym in sorted(set((d.year,d.month) for d in days)):
        ds=[d for d in days if (d.year,d.month)==ym]
        req.append({'product_type':['reanalysis'],'variable':['2m_temperature','2m_dewpoint_temperature','10m_u_component_of_wind','10m_v_component_of_wind'],'year':[str(ym[0])],'month':[f'{ym[1]:02d}'],'day':[f'{d.day:02d}' for d in ds],'time':[f'{h:02d}:00' for h in range(24)],'area':AREA,'data_format':'netcdf','download_format':'unarchived'})
    cams={'variable':['particulate_matter_2.5um'],'date':[f'{start}/{(datetime.date.fromisoformat(end)+datetime.timedelta(days=1)).isoformat()}'],'time':[f'{h:02d}:00' for h in range(0,24,3)],'area':AREA,'data_format':'netcdf'}
    return req,cams
def main(download=False):
    ROOT.mkdir(exist_ok=True)
    manifest={}
    for ep,(start,end) in EPISODES.items():
        er,ca=requests_for_dates(start,end);manifest[ep]={'source_ERA5':'reanalysis-era5-single-levels','source_CAMS':'cams-global-reanalysis-eac4','era5_requests':er,'cams_request':ca,'status':'planned; no observations acquired'}
    (ROOT/'requests.json').write_text(json.dumps(manifest,indent=2))
    if not download:return
    import cdsapi
    cds_key=os.environ.get('CDS_API_KEY');ads_key=os.environ.get('ADS_API_KEY')
    if not (cds_key and ads_key):raise SystemExit('Set CDS_API_KEY and ADS_API_KEY locally after accepting dataset terms. Do not share tokens in chat.')
    cds=cdsapi.Client(url='https://cds.climate.copernicus.eu/api',key=cds_key)
    ads=cdsapi.Client(url='https://ads.atmosphere.copernicus.eu/api',key=ads_key)
    for ep,m in manifest.items():
        for j,req in enumerate(m['era5_requests']):
            target=ROOT/f'{ep}_era5_{j}.nc'
            cds.retrieve('reanalysis-era5-single-levels',req,str(target))
        target=ROOT/f'{ep}_cams_pm25.nc'
        ads.retrieve('cams-global-reanalysis-eac4',m['cams_request'],str(target))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--download',action='store_true');args=p.parse_args();main(args.download)

