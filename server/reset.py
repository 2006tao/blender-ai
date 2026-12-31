"""Reset local WorldForge demo project state (keeps handoff fixtures untouched)."""
from __future__ import annotations

import shutil

from server.config import get_data_dir
from server.db import Database
from server.scene import SceneEngine


def main() -> None:
    ddir = get_data_dir()
    for sub in ("tmp", "observations"):
        p = ddir / sub
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            p.mkdir(parents=True, exist_ok=True)
    db = Database(ddir / "worldforge.db")
    scene = SceneEngine(db, data_dir=ddir)
    snap = scene.ensure_demo_project(reset=True)
    print(f"Reset project={snap['project']['id']} headRevision={snap['headRevision']} objects={len(snap['objects'])}")


if __name__ == "__main__":
    main()
