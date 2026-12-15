"""Optional. The experiment can run offline from results/group_lookup.csv."""
from urllib.request import urlopen
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent
URLS={
    'asec.zip':'https://www2.census.gov/programs-surveys/cps/datasets/2007/march/asec2007_pubuse_tax2.zip',
    'scf.zip':'https://www.federalreserve.gov/econres/files/scfp2007excel.zip',
    'atus.gz':'https://raw.githubusercontent.com/UBICenter/time-use-services/d82a2f87d23bf17ca108e797c524c783a1e106aa/data/atussum_0319.dat.gz',
}
if __name__=='__main__':
    cache=HERE/'cache'
    cache.mkdir(exist_ok=True)
    sums=json.loads((HERE/'results/features.json').read_text())['sha256']
    for file,url in URLS.items():
        path=cache/file
        if not path.exists():
            with urlopen(url,timeout=180) as resp:
                data=resp.read()
        else:
            data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=sums[file]:
            raise ValueError(f'{file}: source differs from the 2007 snapshot. Check its version before rebuilding.')
        if not path.exists():path.write_bytes(data)
        print(file,'verified')
