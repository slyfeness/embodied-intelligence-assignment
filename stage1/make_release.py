"""Stream-verify release archives and record the contributed bytes."""
import hashlib
from pathlib import Path
import sys
import tarfile

from tools.package_receipt import CREDENTIAL
from train.run import dump, sha


def main(labels):
    root=Path("stage1/release")
    ledger=[]
    assets=[]
    for name in sorted(labels):
        archive=root/name
        registered=set()
        with tarfile.open(archive,"r|gz") as package:
            for node in package:
                relative=Path(node.name)
                assert not relative.is_absolute() and ".." not in relative.parts and node.name not in registered
                registered.add(node.name)
                if node.isdir():
                    continue
                assert node.isfile(),node.name
                data=package.extractfile(node)
                digest=hashlib.sha256()
                seen=0
                prior=b""
                while part:=data.read(1024*1024):
                    assert not CREDENTIAL.search(prior+part),node.name
                    digest.update(part)
                    prior=part[-96:]
                    seen+=len(part)
                assert seen==node.size
                ledger.append(dict(asset=name,member=node.name,size=seen,sha256=digest.hexdigest()))
        assets.append(dict(name=name,size=archive.stat().st_size,sha256=sha(archive)))
        print(name,archive.stat().st_size,len(registered),flush=True)
    sums=root/"SHA256SUMS.txt"
    sums.write_text("".join(r["sha256"]+"  "+r["name"]+"\n" for r in assets))
    assets.append(dict(name=sums.name,size=sums.stat().st_size,sha256=sha(sums)))
    dump(root/"SHA_MANIFEST.json",assets)
    dump("stage1/reports/RELEASE_FILES.json",assets)
    dump("stage1/reports/RELEASE_ARCHIVES.json",ledger)


if __name__=="__main__":
    main(sys.argv[1:])
