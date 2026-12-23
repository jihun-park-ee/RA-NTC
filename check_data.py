"""Verify the hashes of the three COST2100 indoor splits before training."""

import argparse
import json
from pathlib import Path
from ra_ntc.codec import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=Path("data"))
    paths = parser.parse_args().data
    known = json.loads((Path(__file__).parent / "reference/indoor_files.json").read_text())
    for name, record in known.items():
        sha = digest(paths / name)
        if sha == record["official_file_sha256"]:
            layout = "public flat HT"
        elif sha == record["project_file_sha256"]:
            layout = "stored NTC input"
        else:
            raise ValueError(f"Unrecognized file hash for {name}. Check the split and array order.")
        print(f"{name}: {record['n']} samples, {layout}, SHA-256 verified.")


if __name__ == "__main__":
    main()
