"""Build the standalone evaluation handoff with the SDK bundled in fast.pyz."""
import hashlib
from io import BytesIO
from pathlib import Path
import zipfile


def main():
    root = Path(__file__).resolve().parent
    sources = {"__main__.py": b"from handoff import main\n\nraise SystemExit(main())\n"}
    for name in ("fast.py", "slow.py", "handoff.py"):
        sources[name] = (root / name).read_bytes().replace(b"\r\n", b"\n")
    for name, source in sources.items():
        compile(source, name, "exec")

    archive = BytesIO()
    archive.write(b"#!/usr/bin/env python3\n")
    with zipfile.ZipFile(root / "fast.pyz") as base, zipfile.ZipFile(archive, "w") as out:
        for name in sorted(set(base.namelist()) | sources.keys()):
            data = sources[name] if name in sources else base.read(name)
            entry = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            entry.create_system = 3
            out.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)

    artifact = root / "eval.pyz"
    payload = archive.getvalue()
    artifact.write_bytes(payload)
    artifact.chmod(0o755)
    print(artifact.name, len(payload), hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
