"""Compare a reproduction against the reference files with SHA-256."""

import argparse
from hashlib import sha256
from pathlib import Path


def inventory(folder):
    if not folder.is_dir():
        raise SystemExit(f"Directory does not exist: {folder}")
    return {
        p.relative_to(folder): sha256(p.read_bytes()).hexdigest()
        for p in folder.rglob("*")
        if p.is_file()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    reference = Path(__file__).resolve().parents[1] / "results"
    if args.directory.resolve() == reference.resolve():
        parser.error("Provide a separate reproduction directory.")
    expected, actual = inventory(reference), inventory(args.directory)
    differences = sorted(
        path
        for path in expected.keys() | actual.keys()
        if expected.get(path) != actual.get(path)
    )
    if differences:
        for path in differences:
            issue = (
                "missing"
                if path not in actual
                else "extra"
                if path not in expected
                else "changed"
            )
            print(f"{issue:8} {path}")
        raise SystemExit(1)
    print(f"All {len(expected)} output files match byte for byte.")


if __name__ == "__main__":
    main()
