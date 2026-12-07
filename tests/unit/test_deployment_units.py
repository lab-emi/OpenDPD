"""Deployment unit, container, firewall, and lockfile invariants (migrated from public-studio.md)."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DEPLOY_WEB = ROOT / "deployment" / "web"
pytestmark = pytest.mark.skipif(not DEPLOY_WEB.is_dir(), reason="deployment/web not present")


def _read(name: str) -> str:
    return (DEPLOY_WEB / name).read_text(encoding="utf-8")


def test_gpu_service_wants_cdi_and_tmpfiles_cover_every_run_readwrite_path():
    service = _read("opendpd-gpu.service")
    tmpfiles = _read("opendpd-gpu.tmpfiles.conf")

    assert re.search(r"^Wants=.*\bopendpd-gpu-cdi\.service\b", service, re.M)
    assert not re.search(r"^Requires=.*\bopendpd-gpu-cdi\.service\b", service, re.M)
    assert re.search(r"^IPAddressDeny=any$", service, re.M)
    assert re.search(r"^IPAddressAllow=127\.0\.0\.0/8$", service, re.M)
    assert re.search(r"^NoNewPrivileges=yes$", service, re.M)
    assert re.search(r"^LimitCORE=0$", service, re.M)
    assert re.search(r"^MemorySwapMax=0$", service, re.M)
    for secret in ("admin_ed25519", "tunnel.token", "/var/lib/opendpd-sandbox"):
        assert re.search(rf"^InaccessiblePaths=.*{re.escape(secret)}", service, re.M), secret

    rw_line = re.search(r"^ReadWritePaths=(.+)$", service, re.M)
    assert rw_line is not None
    run_paths = {p for p in rw_line.group(1).split() if p.startswith("/run/") and p != "/run/lock"}
    tmpfile_dirs = set(re.findall(r"^d\s+(/run/\S+)\s+", tmpfiles, re.M))
    missing = run_paths - tmpfile_dirs
    assert not missing, f"ReadWritePaths missing from opendpd-gpu.tmpfiles.conf (would fail reboot): {sorted(missing)}"


def test_web_vm_and_guest_service_isolation_and_reset_timer():
    vm = _read("opendpd-web-vm.service")
    for required in (
        "restrict=on",
        "hostfwd=tcp:127.0.0.1:22224-:22",
        "hostfwd=tcp:127.0.0.1:18765-:8765",
        "virtio-balloon-pci,free-page-reporting=on",
        "cache=none",
        "MemorySwapMax=0",
        "LimitCORE=0",
        "NoNewPrivileges=yes",
        "CapabilityBoundingSet=",
    ):
        assert required in vm, f"opendpd-web-vm.service missing {required}"

    guest = _read("opendpd-web.service")
    for required in (
        "TimeoutStopSec=20",
        "MemorySwapMax=0",
        "LimitCORE=0",
        "NoNewPrivileges=yes",
        "CapabilityBoundingSet=",
        "TemporaryFileSystem=/run/opendpd-web:",
        "Requires=opendpd-web-reset.timer",
    ):
        assert required in guest, f"opendpd-web.service missing {required}"

    timer = _read("opendpd-web-reset.timer")
    assert "OnCalendar=*-*-* 11,23:59:00 UTC" in timer
    assert "Unit=opendpd-web-reset.service" in timer


def test_gpu_containerfile_and_tunnel_guard_hardening():
    containerfile = _read("GpuContainerfile")
    assert re.search(r"^FROM\s+\S+@sha256:[0-9a-f]{64}$", containerfile, re.M), "base image must be digest-pinned"
    assert "--require-hashes" in containerfile
    assert re.search(r"^USER\s+65532(?::65532)?$", containerfile, re.M)
    assert "chmod -R a-w /opt/opendpd" in containerfile

    guard = _read("tunnel-guard.sh")
    assert "table inet opendpd_tunnel" in guard
    assert "ip daddr 127.0.0.1 tcp dport 18765 accept" in guard
    assert "reject" in guard


def test_deployment_lockfiles_pin_sha256_hashes_for_every_package():
    for name in ("requirements-vm.lock", "requirements-gpu.lock"):
        lines = _read(name).splitlines()
        packages = []
        current = None
        has_hash = False
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("--hash=sha256:"):
                has_hash = True
            elif "==" in line and not line.startswith("-"):
                if current is not None:
                    packages.append((current, has_hash))
                current = line.rstrip("\\").strip()
                has_hash = False
        if current is not None:
            packages.append((current, has_hash))
        assert packages, f"{name} has no pinned packages"
        unhashed = [pkg for pkg, ok in packages if not ok]
        assert not unhashed, f"{name} has packages without --hash=sha256: {unhashed[:5]}"
