"""Verify the archived experimental files without connecting to any device."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent / "pi_archive"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    errors = []
    entries = manifest["entries"]
    for item in entries:
        path = (root / item["path"]).resolve()
        if not path.is_relative_to(root.resolve()):
            errors.append(f"invalid path: {item['path']}")
            continue
        if not path.is_file():
            errors.append(f"missing: {item['path']}")
            continue
        data = path.read_bytes()
        if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
            errors.append(f"mismatch: {item['path']}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Verified {len(entries)} archived files, {sum(x['bytes'] for x in entries):,} bytes.")


if __name__ == "__main__":
    main()
