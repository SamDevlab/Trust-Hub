"""Reassemble the previously qualified portable model from verified parts.

Only run against the named artifact manifest. No source documents are included.
The output directory must not exist; validation precedes extraction.
"""
import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source, target = args.parts.resolve(), args.output.resolve()
    assert not target.exists(), "Output already exists"
    manifest = json.loads((source / "transfer-manifest.json").read_text())
    assert manifest["source_run"] == 49416644797
    assert manifest["source_artifact"] == 16819519061
    assert len(manifest["parts"]) == 15
    assert manifest["archive_sha256"] == "1310773e5e0807805f9d14155646bac085f6970ecd8f81dc58e2473296c455a6"
    for i, part in enumerate(manifest["parts"]):
        assert part["name"] == f"part-{i:02d}"
        p = source / part["name"]
        assert p.is_file() and p.stat().st_size == part["bytes"]
        assert digest(p) == part["sha256"]
    archive = source / "verified-portable.tar"
    assert not archive.exists(), "Archive already exists"
    with archive.open("xb") as out:
        for part in manifest["parts"]:
            with (source / part["name"]).open("rb") as stream:
                shutil.copyfileobj(stream, out)
    assert archive.stat().st_size == manifest["archive_bytes"]
    assert digest(archive) == manifest["archive_sha256"]
    allowed = {"MODEL-PROVENANCE.txt", "SDK-LICENSE", "requirements-resolved.txt",
               "ort-embedding16"}
    with tarfile.open(archive, "r") as tar:
        for member in tar.getmembers():
            path = Path(member.name)
            assert not path.is_absolute() and ".." not in path.parts
            assert path.parts and path.parts[0] in allowed
            assert member.isfile() or member.isdir()
        target.mkdir(mode=0o700)
        tar.extractall(target, filter="data")
    model = target / "ort-embedding16"
    hashes = json.loads((model / "sha256.json").read_text())
    actual = {str(p.relative_to(model)): digest(p)
              for p in model.rglob("*") if p.is_file() and p.name != "sha256.json"}
    assert actual == hashes
    print(json.dumps({"artifact_verified": True, "files": len(hashes),
                      "onnx_bytes": (model / "model.onnx").stat().st_size}))


if __name__ == "__main__":
    main()
