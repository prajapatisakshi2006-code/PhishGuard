from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

from backend.model import DATASET_PATH, DATASET_SHA256, DATASET_URL


def main() -> None:
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="phishguard-dataset-", suffix=".csv", dir=DATASET_PATH.parent)
    os.close(fd)
    try:
        request = urllib.request.Request(DATASET_URL, headers={"User-Agent": "PhishGuardAI/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response, open(temporary, "wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        digest = hashlib.sha256(Path(temporary).read_bytes()).hexdigest()
        if digest != DATASET_SHA256:
            raise RuntimeError(f"Dataset checksum mismatch. Expected {DATASET_SHA256}, got {digest}.")
        os.replace(temporary, DATASET_PATH)
        print(f"Verified dataset saved to {DATASET_PATH}")
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


if __name__ == "__main__":
    main()
