"""Optional downloads to regenerate lookups. The distributed model run is offline."""
import hashlib,json
from pathlib import Path
import argparse, urllib.request,shutil
D=Path(__file__).resolve().parent
C=D.parent/'cache'
URLS={
    "acs08.zip": "https://www2.census.gov/programs-surveys/acs/data/pums/2008/1-Year/csv_pus.zip",
    "gss06.zip": "https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/2006_stata.zip",
    "gss08.zip": "https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/2008_stata.zip",
    "gss04.zip": "https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/2004_stata.zip",
    "gss02.zip": "https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/2002_stata.zip",
    "gss00.zip": "https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/2000_stata.zip",
    "acs_h08.zip": "https://www2.census.gov/programs-surveys/acs/data/pums/2008/1-Year/csv_hus.zip",
    "nhds07.txt": "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHDS/nhds07/NHDS07_PUF.txt",
    "nhts01.zip": "https://nhts.ornl.gov/2001/download/Ascii.zip"
}
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--record',action='store_true')
    args=ap.parse_args()
    C.mkdir(exist_ok=True)
    manifest=D/'sources.json'
    data={} if args.record else json.loads(manifest.read_text())
    for name,url in URLS.items():
        file=C/name
        if not file.exists():
            temp=file.with_suffix(file.suffix+'.part')
            with urllib.request.urlopen(url,timeout=180) as r,temp.open('wb') as f:
                shutil.copyfileobj(r,f)
            if not args.record and digest(temp)!=data[name]['sha256']:
                raise ValueError(f'{name} differs from the recorded release.')
            temp.replace(file)
        h=digest(file)
        if args.record:data[name]={'url':url,'sha256':h,'bytes':file.stat().st_size}
        else:assert data[name]['sha256']==h
        print(name,'verified')
    if args.record:manifest.write_text(json.dumps(data,indent=2))
