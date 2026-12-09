"""Archive the public experiment's raw artifacts and verify file-level round trips."""
import csv
import hashlib
import json
from pathlib import Path
import re
import tarfile

ROOT = Path("brax_diagnostics")
OUTPUT = ROOT/"release"
WORK = ROOT/"data"
SECRET = re.compile(rb"-----BEGIN [A-Z ]{0,25}PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}"
                    rb"|github_pat_[A-Za-z0-9_]{40,}|sk-(?:proj-|ant-)?[A-Za-z0-9_-]{35,}|AKIA[0-9A-Z]{16}")


def files(root):
    return sorted(p for p in root.rglob("*") if p.is_file())


def checked_hash(stream, label):
    sha = hashlib.sha256()
    overlap = b""
    while chunk := stream.read(2**20):
        if SECRET.search(overlap + chunk):
            raise RuntimeError(f"Credential-shaped data requires review at {label}")
        sha.update(chunk)
        overlap = chunk[-256:]
    return sha.hexdigest()


def archive(name, paths):
    target = OUTPUT/name
    temp = target.with_suffix(".tmp")
    rows = []
    assert paths and len(set(paths)) == len(paths)
    with tarfile.open(temp, "w:gz", compresslevel=3) as out:
        for p in sorted(paths):
            assert p.is_file() and not p.is_symlink(), p
            with p.open("rb") as content:
                digest = checked_hash(content, str(p))
            rows.append(dict(asset=name, path=p.as_posix(), size=p.stat().st_size, sha256=digest))
            out.add(p, arcname=p.as_posix(), recursive=False)
    with tarfile.open(temp) as reopened:
        for row, member in zip(rows,reopened,strict=True):
            assert member.isfile() and member.name==row["path"] and member.size==row["size"]
            assert checked_hash(reopened.extractfile(member),member.name)==row["sha256"]
    temp.replace(target)
    return rows


def main():
    OUTPUT.mkdir(exist_ok=True)
    assert (ROOT/"reports"/"integrity_eval.json").is_file()
    training = files(WORK/"dev9001") + files(WORK/"preflight") + [WORK/"official_source_receipt.json"]
    logs = files(ROOT/"logs")
    inventory = archive("Go1_Brax9001_Training.tar.gz", training+logs)
    for label in ("25","50","75","100"):
        inventory += archive(f"Go1_Brax9001_Assay_{label}.tar.gz",files(WORK/"eval"/label))
    depot = ROOT/"reports"/"RAW_FILE_MANIFEST.csv"
    with depot.open("w", newline="") as fd:
        writer = csv.DictWriter(fd,list(inventory[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(inventory)
    manifest = []
    for p in sorted(OUTPUT.glob("*.tar.gz")):
        with p.open("rb") as fd:
            digest=hashlib.file_digest(fd,"sha256").hexdigest()
        manifest.append(dict(name=p.name, size=p.stat().st_size, sha256=digest))
    sums=OUTPUT/"SHA256SUMS.txt"
    sums.write_text("".join(f"{r['sha256']}  {r['name']}\n" for r in manifest))
    with sums.open("rb") as fd:
        manifest.append(dict(name=sums.name,size=sums.stat().st_size,sha256=hashlib.file_digest(fd,"sha256").hexdigest()))
    (OUTPUT/"SHA_MANIFEST.json").write_text(json.dumps(manifest,indent=2)+"\n")
    (ROOT/"reports"/"ASSET_MANIFEST.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"ARCHIVE_CHECKED {len(inventory)} members in {len(manifest)-1} archives",flush=True)


if __name__ == "__main__":
    main()
