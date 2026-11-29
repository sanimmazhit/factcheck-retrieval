"""Download and extract the SciFact dataset into the data/ folder."""
import tarfile
import urllib.request
from pathlib import Path

URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    archive = DATA_DIR / "scifact.tar.gz"

    if not archive.exists():
        print("Downloading SciFact...")
        urllib.request.urlretrieve(URL, archive)

    with tarfile.open(archive) as tar:
        tar.extractall(DATA_DIR)

    print("Files found:")
    for f in sorted(DATA_DIR.rglob("*.jsonl")):
        print("  ", f.relative_to(DATA_DIR))


if __name__ == "__main__":
    main()