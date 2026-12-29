"""Compare the unfiltered CTest inventory with the selected JUnit suites."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

reports = Path(sys.argv[1])
expected = {"cpu": set(), "gpu": set()}
for test in json.loads((reports / "tests.json").read_text())["tests"]:
    name = test["name"]
    properties = {p["name"]: p["value"] for p in test["properties"]}
    module = Path(properties["WORKING_DIRECTORY"]).name
    labels = set(properties.get("LABELS", []))
    backend = "gpu" if "--gpu" in test["command"] else "cpu"
    if labels.intersection(expected) != {backend} or module not in labels:
        raise SystemExit(f"{name} requires labels {backend} and {module}, got {labels}")
    if any(name in tests for tests in expected.values()):
        raise SystemExit(f"Duplicate CTest registration for {name}")
    expected[backend].add(name)

for suite in sys.argv[2:]:
    names = expected[suite]
    seen = set()
    for case in ET.parse(reports / f"{suite}.xml").iter("testcase"):
        name = case.attrib["name"]
        if name in seen or name not in names:
            raise SystemExit(f"Duplicate or unexpected {suite} test {name}")
        if case.get("status") in {"notrun", "disabled"} or any(
            case.find(tag) is not None for tag in ("skipped", "failure", "error")
        ):
            raise SystemExit(f"{suite} test {name} did not pass")
        seen.add(name)
    if not seen or names != seen:
        raise SystemExit(f"Missing {suite} tests {sorted(names - seen)}")
    print(f"{suite} passed all {len(seen)} registered tests")
