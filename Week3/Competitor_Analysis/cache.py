"""Saves company searches on disk, so repeating one within a day needs no new request.

Each search gets its own file in the .cache folder. Delete the folder to start fresh.
"""

import hashlib
import json
import time
from pathlib import Path

FOLDER = Path(__file__).parent.parent / ".cache"
MAX_AGE = 24 * 60 * 60  # Seconds. Older results are fetched again.


def get_path(tasks: list[str], inputs: dict) -> Path:
    # Capital letters don't make it a different question.
    question = json.dumps([tasks, inputs], sort_keys=True).casefold()
    key = hashlib.sha256(question.encode())
    # Changing the agents' code makes the results they saved earlier out of date.
    for file in sorted(Path(__file__).parent.glob("*.py")):
        key.update(file.read_bytes())
    return FOLDER / f"{key.hexdigest()}.json"


def is_fresh(path: Path) -> bool:
    return time.time() - path.stat().st_mtime < MAX_AGE


def load(tasks: list[str], inputs: dict) -> dict | None:
    """The saved result for this question, or None if there is no recent one."""
    try:
        path = get_path(tasks, inputs)
        return json.loads(path.read_text("utf-8")) if is_fresh(path) else None
    except (OSError, ValueError):
        return None


def save(tasks: list[str], inputs: dict, result: dict) -> None:
    try:
        FOLDER.mkdir(exist_ok=True)
        path = get_path(tasks, inputs)
        # Renamed when complete, so a half-written file is never read.
        partial = path.with_suffix(".tmp")
        partial.write_text(json.dumps(result), "utf-8")
        partial.replace(path)
        for old in FOLDER.glob("*.json"):
            if not is_fresh(old):
                old.unlink()
    except OSError as error:
        # The result can still be shown, it just won't be remembered.
        print(f"The result couldn't be saved: {error!r}")
