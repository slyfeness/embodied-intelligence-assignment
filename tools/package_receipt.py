"""Re-read each public asset and write content digests and an archive ledger."""
import hashlib
from pathlib import Path
import re
import sys
import tarfile

from train.run import dump, sha

CREDENTIAL = re.compile(
    rb"(?:-----BEGIN [A-Z ]{0,24}PRIVATE KEY-----|github_pat_[A-Za-z0-9_]{40,}|"
    rb"gh[pousr]_[A-Za-z0-9]{30,}|sk-(?:proj-|ant-)?[A-Za-z0-9_-]{30,}|AKIA[0-9A-Z]{16})"
)


def main(names):
    root = Path("release")
    assets, entries = [], []
    assert len(names) == len(set(names))
    for name in sorted(names):
        path = root/name
        if name.endswith(".tar.gz"):
            with tarfile.open(path,"r|gz") as members:
                seen = set()
                for item in members:
                    relative = Path(item.name)
                    assert not relative.is_absolute() and ".." not in relative.parts
                    assert item.name not in seen
                    seen.add(item.name)
                    if item.isdir():
                        continue
                    assert item.isfile(),item.name
                    stream = members.extractfile(item)
                    hash_ = hashlib.sha256()
                    last = b""
                    size = 0
                    while block := stream.read(1024*1024):
                        assert not CREDENTIAL.search(last+block),item.name
                        hash_.update(block)
                        last = block[-96:]
                        size += len(block)
                    assert size == item.size
                    entries.append(dict(asset=name,member=item.name,bytes=size,sha256=hash_.hexdigest()))
        assets.append(dict(name=name,size=path.stat().st_size,sha256=sha(path)))
    (root/"SHA256SUMS.txt").write_text("".join(row["sha256"]+"  "+row["name"]+"\n" for row in assets))
    assets.append(dict(name="SHA256SUMS.txt",size=(root/"SHA256SUMS.txt").stat().st_size,
                       sha256=sha(root/"SHA256SUMS.txt")))
    dump(root/"SHA_MANIFEST.json",assets)
    dump("results/summary/RELEASE_ARCHIVE_CONTENTS.json",entries)
    dump("results/summary/RELEASE_SHA256.json",assets)


if __name__ == "__main__":
    main(sys.argv[1:])
