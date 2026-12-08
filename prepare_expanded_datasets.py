"""Restore the exact published CSV and metadata members from StraTyper's ZIPs."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
MANIFESTS=ROOT/"data/manifests"
STAGED=ROOT/"runs/expanded_experiments/manifests"
ARCHIVES={"NYC-E":"education", "NYC-CG":"city_government"}


def write_checked(destination, payload, expected):
    if not destination.is_relative_to(ROOT):
        raise ValueError(f"Destination outside repository: {destination}")
    got=sha256(payload).hexdigest()
    if not expected or got != expected:
        raise ValueError(f"Input hash differs for {destination.name}: {got}")
    if destination.is_file():
        if sha256(destination.read_bytes()).hexdigest()!=got:
            raise ValueError(f"Existing input differs: {destination}")
        return
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open("xb") as handle:
        handle.write(payload)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True, help="Folder containing datasets/ and metadata/ ZIPs.")
    parser.add_argument("--scope", choices=("subset-20","pilot","all"), default="subset-20")
    args=parser.parse_args()
    source_paths=[]
    if args.scope in ("subset-20","all"):
        source_paths.extend(MANIFESTS/f"{d}_subset-20.json" for d in ARCHIVES)
    if args.scope in ("pilot","all"):
        source_paths.append(MANIFESTS/"NYC-E_pilot.json")
    official=json.loads((ROOT/"results/main/evaluation_metadata.json").read_text(encoding="utf-8"))["input_sha256"]
    for source in source_paths:
        manifest=json.loads(source.read_text(encoding="utf-8"))
        name=ARCHIVES[manifest["dataset_id"]]
        with ExitStack() as stack:
            data_zip=stack.enter_context(ZipFile(args.archives/"datasets"/f"{name}.zip"))
            metadata_zip=stack.enter_context(ZipFile(args.archives/"metadata"/f"{name}.zip"))
            for table in manifest["tables"]:
                write_checked((ROOT/table["path"]).resolve(),data_zip.read(table["archive_member"]),table["sha256"])
                if target:=table["metadata"]:
                    expected=table.get("metadata_sha256") or official.get("@repo/"+target) or official.get(target)
                    write_checked((ROOT/target).resolve(),metadata_zip.read(table["metadata_member"]),expected)
        if manifest["scope"]=="subset-20":
            STAGED.mkdir(parents=True,exist_ok=True)
            destination=STAGED/source.name
            if not destination.is_file():
                copyfile(source,destination)
            elif destination.read_bytes()!=source.read_bytes():
                raise ValueError(f"Existing staged manifest differs: {destination}")
        print(f'{manifest["dataset_id"]}/{manifest["scope"]}: {len(manifest["tables"])} verified tables')


if __name__=="__main__":
    main()

