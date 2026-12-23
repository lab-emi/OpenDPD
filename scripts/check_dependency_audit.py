"""Run strict pip-audit and apply the temporary, application-specific Pillow assessment."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
ADVISORY = {"CVE-2026-137940", "GHSA-rr9w-vmjp-9cg9"}
EXPIRES = datetime(2027, 1, 15, tzinfo=timezone.utc)
VERSION = "13.0.0"


def latest_pillow():
    with urllib.request.urlopen("https://pypi.org/pypi/pillow/json", timeout=15) as response:
        return json.load(response)["info"]["version"]


def uses_image_math(root):
    # Include the installed packages, legacy top-level entry points and scripts.
    # Check literal module references too, including normal dynamic imports.
    for path in root.rglob("*.py"):
        parts = path.relative_to(root).parts
        if parts[0] in {"tests", ".venv", "build", "dist", "frontend", ".git"}:
            continue
        if parts == ("scripts", "check_dependency_audit.py"):
            continue
        code = path.read_bytes().lower()
        if b"imagemath" in code or b"_imagingmath" in code:
            return True
    return False


def unexposed(report, *, root, now, latest):
    """Only one exact unpatched finding qualifies. Incomplete evidence must fail."""
    findings = []
    for package in report["dependencies"]:
        if "skip_reason" in package or not isinstance(package.get("vulns"), list):
            return False
        for vuln in package["vulns"]:
            print(package["name"], package["version"], vuln["id"], "fixes", vuln["fix_versions"])
            if (package["name"].lower() != "pillow" or package["version"] != VERSION
                    or vuln["id"] not in ADVISORY or vuln["fix_versions"] != []
                    or set(vuln.get("aliases", [])) - ADVISORY):
                return False
            findings.append(vuln)
    return (len(findings) == 1 and now < EXPIRES and not uses_image_math(root)
            and latest() == VERSION)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requirements")
    parser.add_argument("--osv", action="store_true", help="audit a locked deployment environment")
    args = parser.parse_args()
    command = ["pip-audit", "-s", "osv"] if args.osv else ["uvx", "pip-audit"]
    result = subprocess.run([*command, "--strict", "--no-deps", "--disable-pip", "--format", "json",
                             "--aliases", "-r", args.requirements], stdout=subprocess.PIPE)
    if result.returncode == 0:
        return 0
    if result.returncode == 1 and result.stdout and unexposed(
            json.loads(result.stdout), root=ROOT, now=datetime.now(timezone.utc), latest=latest_pillow):
        print(f"::warning::CVE-2026-137940 remains open in Pillow {VERSION}. "
              f"OpenDPD does not use ImageMath. Assessment expires {EXPIRES.date()} UTC or on a new release.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
