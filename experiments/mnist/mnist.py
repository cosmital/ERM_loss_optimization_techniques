"""Load the original MNIST files and check their published MD5 digests."""
import os,gzip,hashlib,urllib.request
from pathlib import Path
from functools import lru_cache
import numpy as np
M,V,P=1024,512,784
MAXN=24*M
ROOT='https://storage.googleapis.com/cvdf-datasets/mnist/'
D=Path(os.environ.get('REALDIR','data'))
DIGESTS=['f68b3c2dcbeaaa9fbdd348bbdeb94873','d53e105ee54ea40749a09fcbcd1e9432',
         '9fb629c4189551a2d022fa330f9573f3','ec29112dd5afa0611ce80d1b7f02629c']
@lru_cache(None)
def images(part):
    out=[]
    D.mkdir(exist_ok=True,parents=True)
    for j,suffix in enumerate(['-images-idx3-ubyte.gz','-labels-idx1-ubyte.gz']):
        name=part+suffix
        p=D/('mnist-'+name)
        if not p.exists():
            with urllib.request.urlopen(ROOT+name,timeout=180) as req:
                payload=req.read()
            assert hashlib.md5(payload).hexdigest()==DIGESTS[j+(0 if part=='train' else 2)]
            p.write_bytes(payload)
        buf=p.read_bytes()
        assert hashlib.md5(buf).hexdigest()==DIGESTS[j+(0 if part=='train' else 2)]
        out.append(np.frombuffer(gzip.decompress(buf),np.uint8,offset=(16,8)[j]))
    return out[0].reshape(-1,P),out[1]
