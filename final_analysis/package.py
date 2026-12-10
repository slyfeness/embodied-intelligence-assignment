"""Assemble and verify the revised submission, preserving every original payload member."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import shutil
import stat
import struct
import tarfile
import zipfile

from brax_diagnostics.package import checked_hash
from final_analysis.audit import OUT, read, digest, table

OLD=Path("paper_course/release/Go1_Course_Submission_A.zip")
OUTBOX=OUT/"release"
MANIFEST="SHA256SUMS_SUBMISSION.txt"

def safe(name):
    p=PurePosixPath(name)
    assert p.parts and not p.is_absolute() and ".." not in p.parts and "\\" not in name and ":" not in name, name

def old_payload(target):
    manifest={r["name"]:r for r in read("paper_course/release/SHA_MANIFEST.json")}
    assert digest(OLD)==manifest[OLD.name]["sha256"]=="d8da74cc6b0d32c68ac12f6bfc836ade9824ff1e865ff1005e40f6a8d009be8b"
    with zipfile.ZipFile(OLD) as original:
        inv={}
        for line in original.read(MANIFEST).decode().splitlines():
            sha,name=line.split("  ",1)
            safe(name)
            assert name not in inv
            inv[name]=sha
        assert set(inv)|{MANIFEST}==set(original.namelist())
        for name,expected in inv.items():
            entry=original.getinfo(name)
            assert not entry.is_dir() and not stat.S_ISLNK(entry.external_attr >> 16), name
            with original.open(entry) as source,target.open(name,"w",force_zip64=True) as dest:
                sha=hashlib.sha256()
                while block:=source.read(1<<20):
                    dest.write(block)
                    sha.update(block)
                assert sha.hexdigest()==expected,name
        return inv

def supplement():
    entries=[]
    for path in OUT.rglob("*"):
        relative=path.relative_to(OUT)
        if path.is_file() and relative.parts[0] not in ("control","release") and "__pycache__" not in relative.parts:
            if path.name not in ("ASSET_MANIFEST.json","PACKAGE_VALIDATION.json"):
                entries.append((path,path.as_posix()))
    return sorted(entries)+[(OUT/"README_SUBMISSION.md","README_FINAL.md")]

def sum_file(path):
    with path.open("rb") as file:
        return checked_hash(file,str(path))

def info(path):
    return dict(name=path.name,size=path.stat().st_size,sha256=digest(path))

def main():
    OUTBOX.mkdir(exist_ok=True)
    qa=read(OUT/"REPORT_QA.json")
    assert 12<=qa["body_pages"]<=20
    imgs=list((OUT/"figures").glob("*.png"))+list((OUT/"raw/frames").glob("*.png"))+list(Path("paper_course/figures").glob("*.png"))
    for path in imgs:
        with path.open("rb") as f:
            h=f.read(24)
        assert h[:8]==b"\x89PNG\r\n\x1a\n",path
        w,height=struct.unpack(">II",h[16:24])
        assert w>=1280 and height>=720,(path,w,height)
    src=read(OUT/"FRAME_INDEX.json")
    assert len(src)==24 and all(Path(x["file"]).is_file() for x in src)
    assert len(table(OUT/"stats/DIAGNOSTIC_BY_EPISODE.csv"))==432
    native=OUTBOX/"学号-姓名-赛道A.zip"
    files=supplement()
    with zipfile.ZipFile(native,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as target:
        old=old_payload(target)
        sums=dict(old)
        for path,name in files:
            safe(name)
            assert name not in sums and not path.is_symlink(),name
            sums[name]=sum_file(path)
            target.write(path,arcname=name)
        target.writestr(MANIFEST,"".join(f"{h}  {n}\n" for n,h in sums.items()))
    with zipfile.ZipFile(native) as repacked:
        assert len(repacked.infolist())==len(sums)+1
        assert set(repacked.namelist())==set(sums)|{MANIFEST}
        for name,h in sums.items():
            with repacked.open(name) as source:
                assert checked_hash(source,name)==h,name
    final=OUTBOX/"Go1_Final_Course_Submission_A.zip"
    shutil.copyfile(native,final)
    assert digest(native)==digest(final)
    report=OUTBOX/"Go1_Final_Report.pdf"
    shutil.copyfile(OUT/"report/REPORT.pdf",report)
    assert digest(report)==digest(OUT/"report/REPORT.pdf")
    diagnostics=OUTBOX/"Go1_Final_Diagnostics.tar.gz"
    selected=[(p,n) for p,n in files if n.startswith("final_analysis/raw/")] + [
        (OUT/"protocol.json","final_analysis/protocol.json"),
        (OUT/"FRAME_INDEX.json","final_analysis/FRAME_INDEX.json"),
        (OUT/"stats/DIAGNOSTIC_BY_EPISODE.csv","final_analysis/stats/DIAGNOSTIC_BY_EPISODE.csv")]
    with tarfile.open(diagnostics,"w:gz",compresslevel=3) as tar:
        for p,n in selected:
            tar.add(p,arcname=n,recursive=False)
    with tarfile.open(diagnostics,"r:gz") as tar:
        for item,(_,name) in zip(tar,selected,strict=True):
            assert item.name==name and item.isfile()
            with tar.extractfile(item) as stream:
                assert checked_hash(stream,name)==sums[name],name
    assets=[info(p) for p in (final,report,diagnostics)]
    sumsfile=OUTBOX/"SHA256SUMS.txt"
    sumsfile.write_text("".join(f"{x['sha256']}  {x['name']}\n" for x in assets))
    assets.append(info(sumsfile))
    payload=json.dumps(assets,indent=2)+"\n"
    (OUTBOX/"SHA_MANIFEST.json").write_text(payload)
    (OUT/"ASSET_MANIFEST.json").write_text(payload)
    receipt=dict(original_unchanged_members=len(old),supplemental_members=len(files),verified_zip_payload_files=len(sums),
                 checksum_file=MANIFEST,diagnostic_tar_verified_members=len(selected),checked_pngs=len(imgs),**qa)
    (OUT/"PACKAGE_VALIDATION.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("FINAL_ARCHIVE_VERIFIED",receipt,flush=True)

if __name__=="__main__":
    main()
