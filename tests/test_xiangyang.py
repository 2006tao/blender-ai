from __future__ import annotations

import subprocess
from pathlib import Path

from server.config import detect_xiangyang_dir
from server.xiangyang import XiangyangReadOnlyLoader


def test_m5_xiangyang_readonly_mapping_and_integrity():
    base = detect_xiangyang_dir()
    assert base is not None, "Expected local Xiangyang No. 4 reference workspace"

    # Snapshot git status before read-only access
    status_before = subprocess.run(["git", "-C", str(base), "status", "--porcelain"], capture_output=True, text=True, check=True).stdout

    loader = XiangyangReadOnlyLoader(base)
    idx = loader.load_index()
    assert idx["available"] is True
    assert idx["readOnly"] is True
    assert idx["commit"] == "3c2ded6bea853f4f35ac533ff7383d3efe839688"
    assert idx["totalCampusBuildings"] == 46
    assert idx["mappedCount"] > 0

    # Verify Mingde (A5) = 1124148387 and Zhimei (A4) = 789741119 exact source ID mapping
    a5 = loader.inspect_building("1124148387")
    assert a5 is not None
    assert a5["building"]["name"] == "明德楼（A5）"
    assert a5["building"]["levels"] == 5
    assert a5["building"]["matchStatus"] == "mapped"
    assert any("1124148387" in n for n in a5["building"]["glbNodes"])
    assert len(a5["directNeighbors"]) == 3

    a4 = loader.inspect_building("789741119")
    assert a4 is not None
    assert a4["building"]["name"] == "至美楼（A4）"
    assert a4["building"]["levels"] == 5
    assert a4["building"]["matchStatus"] == "mapped"
    assert any("789741119" in n for n in a4["building"]["glbNodes"])

    # Strictly verify zero writes / zero git status changes in Xiangyang workspace
    status_after = subprocess.run(["git", "-C", str(base), "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
    assert status_after == status_before
