"""Verify downloaded Go1 V4 git files and release archives without extracting them."""
import argparse
import hashlib
import json
from pathlib import Path
from tarfile import open as tar_open


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def verify(repo, assets, git_only):
    manifest=json.loads((repo/"v4/MANIFEST.json").read_text())
    entries=manifest["files"]
    archived={}
    tracked=0
    for name, item in entries.items():
        if item["location"]=="git":
            path=repo/name
            if path.stat().st_size!=item["size"] or sha(path)!=item["sha256"]:
                raise ValueError(f"Git evidence differs from manifest: {name}")
            tracked+=1
        else:
            archived.setdefault(item["location"],{})[name]=item
    if git_only:
        print(f"Verified {tracked} Git files")
        return
    recorded_assets={asset["name"]:asset for asset in manifest["releases"]}
    if set(archived)!=set(recorded_assets):
        raise ValueError("Archive list and member locations differ")
    archived_count=0
    for name, members in sorted(archived.items()):
        path=assets/name
        observed=set()
        recorded=recorded_assets[name]
        if path.stat().st_size!=recorded["size"] or sha(path)!=recorded["sha256"]:
            raise ValueError(f"Archive differs from manifest: {name}")
        with tar_open(path,"r|gz") as bundle:
            for member in bundle:
                if not member.isfile() or member.name not in members or member.name in observed:
                    raise ValueError(f"Unexpected member in {name}: {member.name}")
                known=members[member.name]
                with bundle.extractfile(member) as stream:
                    member_sha=hashlib.file_digest(stream,"sha256").hexdigest()
                    if member.size!=known["size"] or member_sha!=known["sha256"]:
                        raise ValueError(f"Archive member differs: {member.name}")
                observed.add(member.name)
        if observed!=set(members):
            raise ValueError(f"Missing members in {name}")
        archived_count+=len(observed)
    print(f"Verified {tracked} Git files, {len(archived)} archives, {archived_count} members")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo",type=Path)
    parser.add_argument("--assets",type=Path)
    parser.add_argument("--git-only",action="store_true")
    args=parser.parse_args()
    if args.assets is None and not args.git_only:
        parser.error("provide --assets or --git-only")
    verify(args.repo,args.assets,args.git_only)


if __name__=="__main__":
    main()
