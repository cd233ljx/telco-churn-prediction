"""Prepare the paper's exact CSV from the pinned IBM sample or a local copy."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

from src.data import CSV, CSV_HASH, file_sha256

URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "d5371f5d83a446ad5673cbcca3b814b926491f8a/data/Telco-Customer-Churn.csv")


def prepare(content, destination):
    # IBM's Git copy uses LF. Restore only the study file's CRLF line endings.
    content = content.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if hashlib.sha256(content).hexdigest() != CSV_HASH:
        raise ValueError("CSV SHA-256 mismatch. Check the source and row order.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        stream.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-file", type=Path, help="Use an existing Telco CSV offline")
    args = parser.parse_args()
    if CSV.exists():
        if file_sha256(CSV) != CSV_HASH:
            raise ValueError(f"Existing file differs from the study CSV. Inspect it before replacing: {CSV}")
    else:
        if args.from_file:
            content = args.from_file.read_bytes()
        else:
            with urlopen(URL, timeout=60) as response:
                content = response.read()
        prepare(content, CSV)
    print(f"Verified {CSV.name}  SHA-256 {CSV_HASH}")


if __name__ == "__main__":
    main()
