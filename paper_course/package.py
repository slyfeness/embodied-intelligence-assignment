"""Create verified evidence archives and the course submission bundle."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import zipfile

from brax_diagnostics.package import checked_hash

ROOT=Path("paper_course")
DATA=ROOT/"data"
RELEASE=ROOT/"release"
REPORT=ROOT/"reports"
VENDOR=Path("vendor/playground")
ASSSET_ROOT=VENDOR/"mujoco_playground"/"external_deps"/"mujoco_menagerie"
BASE_DIR=Path(os.environ.get("GO1_BASELINE_ROOT",
    "/file_storage01/home/weiyu/lanyi/projects/go1_native_brax_domain_randomization/brax_dr/data"))
SEEDS=(101,202,303)
METHODS=("A","B","G","G-R")


def files(base):
    return [p for p in base.rglob("*") if p.is_file() and not p.is_symlink() and "__pycache__" not in p.parts and p.suffix!=".pyc"]


def build_inventory(paths):
    rows=[]
    for path in sorted(set(paths)):
        assert path.is_file() and not path.is_symlink(),path
        with path.open("rb") as stream:
            hashed=checked_hash(stream,str(path))
        rows.append(dict(path=path.as_posix(),size=path.stat().st_size,sha256=hashed))
    return rows


def archive(name, source):
    path=RELEASE/name
    inv=build_inventory(source)
    with tarfile.open(path,"w:gz",compresslevel=3) as fd:
        for r in inv:
            fd.add(r["path"],arcname=r["path"],recursive=False)
    with tarfile.open(path,"r:gz") as fd:
        for member,r in zip(fd,inv,strict=True):
            assert member.isfile() and member.name==r["path"] and member.size==r["size"]
            assert checked_hash(fd.extractfile(member),member.name)==r["sha256"],member
    return [dict(asset=name,**r) for r in inv]


def submission(bundle):
    path=RELEASE/"学号-姓名-赛道A.zip"
    entries=build_inventory(bundle)
    listing="".join(f"{e['sha256']}  {e['path']}\n" for e in entries)
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as fd:
        for e in entries:
            fd.write(e["path"],arcname=e["path"])
        fd.writestr("SHA256SUMS_SUBMISSION.txt",listing)
    with zipfile.ZipFile(path) as fd:
        assert len(fd.namelist())==len(entries)+1 and fd.read("SHA256SUMS_SUBMISSION.txt").decode()==listing
        for e in entries:
            with fd.open(e["path"]) as member:
                assert checked_hash(member,e["path"])==e["sha256"],e["path"]
    # Keep the canonical course filename locally and use an ASCII Release asset name.
    shutil.copyfile(path,RELEASE/"Go1_Course_Submission_A.zip")
    return entries


def info(path):
    with path.open("rb") as fd:
        return dict(name=path.name,size=path.stat().st_size,sha256=hashlib.file_digest(fd,"sha256").hexdigest())


def main():
    RELEASE.mkdir(exist_ok=True)
    references=DATA/"reference_weights"
    references.mkdir(exist_ok=True)
    for seed in SEEDS:
        native=BASE_DIR/f"seed_{seed}"/"checkpoints/p100.params"
        known=json.loads((DATA/f"reference_extras_{seed}"/"receipt.json").read_text())["weight_sha256"]
        destination=references/f"BASE_{seed}_p100.params"
        if native.is_file():
            assert info(native)["sha256"]==known
            shutil.copyfile(native,destination)
        assert info(destination)["sha256"]==known
    records=[]
    all_source=[]
    for method in METHODS:
        chosen=[]
        for seed in SEEDS:
            chosen+=files(DATA/"formal"/f"{method}_{seed}")
            for pct in (25,50,75,100):
                chosen+=files(DATA/"assays"/f"{method}_{seed}_p{pct}")
            chosen+=files(DATA/"exports"/f"{method}_{seed}")
        ident=method.replace("-","")
        records+=archive(f"Go1_PaperCourse_{ident}.tar.gz",chosen)
        all_source+=chosen
    refs=files(DATA/"development")+files(DATA/"smoke")+files(references)+files(ROOT/"logs")
    refs += files(DATA/"assays"/"G_9001_p100")+files(DATA/"exports"/"G_9001")
    refs += [DATA/"DEVELOPMENT_GATE.json",DATA/"course_tests_passed"]
    for seed in SEEDS:
        refs+=files(DATA/f"boundary_{seed}")+files(DATA/f"reference_extras_{seed}")+files(DATA/"exports"/f"BASE_{seed}")
    records+=archive("Go1_PaperCourse_Reference_Development.tar.gz",refs)
    all_source+=refs
    with (REPORT/"RAW_FILE_MANIFEST.csv").open("w",newline="") as fd:
        w=csv.DictWriter(fd,list(records[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    reports=[p for p in files(REPORT) if p.name!="ASSET_MANIFEST.json"]
    sources=files(ROOT/"configs")+files(ROOT/"figures")+files(ROOT/"report")+reports
    sources+=files(ROOT/"tests")+list(ROOT.glob("*.py"))+list(ROOT.glob("*.sh"))+list(ROOT.glob("*.sbatch"))
    sources += [ROOT/"README.md",Path("docs/PAPER_REPRODUCTION_AUDIT.md"),Path("tools/runtime.sh"),
                Path("stage1/configs/formal_plan.json"),Path("configs/frozen.json"),Path("brax_dr/configs/upstream_receipt.json"),
                Path("brax_dr/randomization.py"),Path("brax_diagnostics/plan.py"),Path("brax_diagnostics/instrument.py"),
                Path("brax_diagnostics/package.py")]
    sources+=files(Path("vendor/rapid"))
    sources+=files(VENDOR/"mujoco_playground")+files(VENDOR/"learning")
    sources += [VENDOR/"LICENSE",VENDOR/"pyproject.toml",Path("docs/LICENSE-UNITREE-GO1"),
                Path("docs/LICENSE-RAPID-LOCOMOTION"),Path("docs/LICENSE-MUJOCO-PLAYGROUND")]
    sources+=files(ASSSET_ROOT/"unitree_go1")
    assert any(p.name=="go1.xml" for p in sources)
    entries=submission(sources+all_source)
    path=RELEASE/"Go1_PaperCourse_REPORT.pdf"
    shutil.copyfile(ROOT/"report/REPORT.pdf",path)
    assets=[info(p) for p in sorted(RELEASE.glob("Go1_*")) if p.is_file()]
    sums=RELEASE/"SHA256SUMS.txt"
    sums.write_text("".join(f"{x['sha256']}  {x['name']}\n" for x in assets))
    assets.append(info(sums))
    payload=json.dumps(assets,indent=2)+"\n"
    (RELEASE/"SHA_MANIFEST.json").write_text(payload)
    (REPORT/"ASSET_MANIFEST.json").write_text(payload)
    print(f"ARCHIVE_VERIFIED {len(records)} raw entries, {len(entries)} submission entries, {len(assets)} uploaded files",flush=True)


if __name__=="__main__":
    main()
