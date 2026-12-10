"""Build release archives with file-level round-trip verification."""
import csv
import hashlib
import json
from pathlib import Path
import tarfile

from brax_diagnostics.package import checked_hash

ROOT=Path("brax_dr")
DATA=ROOT/"data"
RELEASE=ROOT/"release"
REPORTS=ROOT/"reports"


def files(base):
    return sorted(p for p in base.rglob("*") if p.is_file())


def pack(name, source):
    target = RELEASE/name
    temp=target.with_suffix(".tmp")
    ledger=[]
    with tarfile.open(temp,"w:gz",compresslevel=3) as archive:
        assert source
        for path in sorted(set(source)):
            assert not path.is_symlink(), path
            with path.open("rb") as fd:
                hashed=checked_hash(fd,str(path))
            ledger.append(dict(asset=name,path=path.as_posix(),size=path.stat().st_size,sha256=hashed))
            archive.add(path,arcname=path.as_posix(),recursive=False)
    with tarfile.open(temp,"r:gz") as archive:
        for row,member in zip(ledger,archive,strict=True):
            assert member.isfile() and member.name==row["path"] and member.size==row["size"]
            assert checked_hash(archive.extractfile(member),member.name)==row["sha256"],member
    temp.replace(target)
    return ledger


def manifest_file(path):
    with path.open("rb") as fd:
        return dict(name=path.name,size=path.stat().st_size,sha256=hashlib.file_digest(fd,"sha256").hexdigest())


def main():
    RELEASE.mkdir(exist_ok=True)
    control=[f for f in (DATA/"DEVELOPMENT_GATE.json",DATA/"DEVELOPMENT_CONDITIONS.csv",DATA/"FROZEN_FORMAL.json",
                         ROOT/"logs/smoke.log") if f.is_file()]
    ledger=pack("Go1_Brax_DR_Frozen_Protocol.tar.gz",
        files(ROOT/"configs")+files(DATA/"smoke")+control+[Path("stage1/configs/formal_plan.json"),
        Path("stage1/configs/protocol.json"),Path("configs/frozen.json")])
    for seed in (9001,101,202,303):
        root=DATA/f"seed_{seed}"
        if not root.is_dir():
            continue
        assert (root/"eval/100/receipt.json").is_file(),root
        logs=list((ROOT/"logs").glob(f"*_{seed}*.log"))
        ledger.extend(pack(f"Go1_Brax_DR_{seed}.tar.gz",files(root)+logs))
    with (REPORTS/"RAW_FILE_MANIFEST.csv").open("w",newline="") as fd:
        writer=csv.DictWriter(fd,list(ledger[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger)
    items=[manifest_file(p) for p in sorted(RELEASE.glob("*.tar.gz"))]
    sums=RELEASE/"SHA256SUMS.txt"
    sums.write_text("".join(f"{r['sha256']}  {r['name']}\n" for r in items))
    items.append(manifest_file(sums))
    payload=json.dumps(items,indent=2)+"\n"
    (RELEASE/"SHA_MANIFEST.json").write_text(payload)
    (REPORTS/"ASSET_MANIFEST.json").write_text(payload)
    print(f"ARCHIVE_CHECKED {len(ledger)} original files across {len(items)-1} archives",flush=True)


if __name__=="__main__":
    main()
