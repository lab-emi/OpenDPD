"""Host-only GPU agent. Pulls from the VM; never listens on a network socket."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

from opendpd.web.gpu_archive import MAX_BYTES, pack, unpack, read_regular
from opendpd.web.run_limits import DEFAULT_RUN_SECONDS, FLEX_RUN_SECONDS, flexible_runs_enabled
from opendpd.runtime.arena_limits import ARENA_MAX_RUNTIME_SECONDS

LABEL = "opendpd.gpu-worker=true"
stopping = False


def container_timeout_seconds(kind, expires_at, now=None):
    if kind not in {"run", "arena"}:
        raise ValueError("invalid GPU job kind")
    if not math.isfinite(expires_at):
        raise ValueError("invalid GPU job runtime")
    ordinary = FLEX_RUN_SECONDS if flexible_runs_enabled() else DEFAULT_RUN_SECONDS
    ceiling = ARENA_MAX_RUNTIME_SECONDS if kind == "arena" else ordinary
    return int(min(ceiling, expires_at - (time.time() if now is None else now)))


def podman(*args, **kwargs):
    return subprocess.run(["/usr/bin/podman", *args], timeout=30, check=kwargs.pop("check", True), **kwargs)


def cleanup_containers():
    result = podman("ps", "-aq", "--filter", "label=" + LABEL, capture_output=True, text=True)
    for identifier in result.stdout.split():
        podman("rm", "-f", identifier, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def container_options(image, name, seconds):
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", image):
        raise ValueError("GPU image must be pinned by local image ID")
    return ["/usr/bin/podman", "run", "--rm", "--pull=never", "--log-driver=none", "--name", name, "--label", LABEL,
            "--network=none", "--read-only", "--user=65532:65532", "--cap-drop=all",
            "--security-opt=no-new-privileges", "--device=nvidia.com/gpu=0",
            "--memory=6g", "--memory-swap=6g", "--cpus=4", "--pids-limit=128",
            "--ulimit=core=0:0", "--ulimit=fsize=67108864:67108864", "--shm-size=256m",
            "--timeout", str(seconds), "--stop-timeout=3",
            "--tmpfs=/tmp:rw,size=256m,nodev,nosuid,noexec,mode=1777",
            # Only the generated Triton shared libraries need executable storage.
            # Uploads and the ordinary temporary directory remain noexec.
            "--tmpfs=/run/opendpd-triton:rw,size=256m,nodev,nosuid,exec,mode=1777",
            "--env=TRITON_CACHE_DIR=/run/opendpd-triton",
            "--env=HOME=/tmp", "--env=MPLCONFIGDIR=/tmp/matplotlib", "--env=XDG_CACHE_HOME=/tmp/cache",
            "--env=OMP_NUM_THREADS=4", "--env=OPENBLAS_NUM_THREADS=4", "--env=MKL_NUM_THREADS=4",
            "--env=PYTHONDONTWRITEBYTECODE=1", "--env=PYTHONUNBUFFERED=1", "--env=PYTHONSAFEPATH=1", "--workdir=/"]


def container_command(image, name, root, run_id, seconds, kind="run"):
    seconds = container_timeout_seconds(kind, seconds, now=0)
    if seconds <= 0:
        raise ValueError("GPU container runtime must be positive")
    if kind not in {"run", "arena"}:
        raise ValueError("invalid GPU job kind")
    options = container_options(image, name, seconds)
    if kind == "arena":
        # Inductor autotuning a single recurrent model can exhaust the 256 MiB
        # per-job cache. Use the runner's eager path for the three affected keys.
        options.append("--env=OPENDPD_DISABLE_ARENA_COMPILE=1")
    command = [*options,
            "--volume", f"{root}:/workspace:rw,nosuid,nodev,noexec",
            "--entrypoint=python", image, "-P", "-m", "opendpd.web.gpu_container", "--workspace", "/workspace", "--run-id", run_id]
    if kind == "arena":
        command.extend(["--kind", "arena"])
    return command


def arena_capability(image):
    """An old or incomplete pinned image keeps ordinary training available."""
    try:
        result = subprocess.run(
            [*container_options(image, "opendpd-arena-probe", 60), "--entrypoint=python", image,
             "-m", "opendpd.web.gpu_container", "--arena-capability"],
            check=True, timeout=75, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        payload = json.loads(result.stdout)
        value = payload.get("protocol_sha256") if isinstance(payload, dict) else None
        if isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value):
            return value
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


class Agent:
    def __init__(self, root, token, image, port=18765):
        self.root, self.token, self.image = root, token, image
        if not 1024 <= port <= 65535:
            raise ValueError("invalid private VM port")
        self.base = f"http://127.0.0.1:{port}/_gpu"
        # No environment proxy, redirects or arbitrary URLs from server responses.
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        from opendpd.services.server_status import ResourceSampler
        self.resources = ResourceSampler(include_gpu=True)
        self.last_resources = None

    def publish_resources(self):
        sample = self.resources.snapshot()
        if not sample.stale and sample.load.sampled_at != self.last_resources:
            self.last_resources = sample.load.sampled_at
            try:
                self.request('/resources', sample.load.model_dump(mode='json'), timeout=2)
            except (OSError, ValueError):
                pass  # Optional telemetry must never interrupt a training lease.

    def request(self, path, body=None, job=None, code=None, *, timeout=20):
        headers = {"X-OpenDPD-GPU": self.token, "Content-Type": "application/json"}
        if job:
            headers["X-OpenDPD-Lease"] = job["lease"]
        if code is not None:
            headers["X-OpenDPD-Exit"] = str(code)
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        request = urllib.request.Request(self.base + path, data=body, headers=headers)
        with self.http.open(request, timeout=timeout) as response:
            data = response.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError("GPU response exceeds transfer limit")
            return json.loads(data) if response.headers.get_content_type() == "application/json" else data

    def update(self, job, root, offsets):
        def read(name, offset=0, limit=64 * 1024 * 1024):
            return read_regular(root, f"runs/{job['run_id']}/{name}", offset, limit)
        self.publish_resources()
        payload = dict(offsets)
        arena = job.get("kind", "run") == "arena"
        streams = [("log", "logs/worker.log")] if arena else [("log", "logs/worker.log"), ("events", "events.jsonl")]
        for key, name in streams:
            data = read(name, offsets.get(key + "_offset", 0), 256 * 1024)
            payload[key] = base64.b64encode(data).decode()
        live = b"" if arena else read("live.json", limit=2 * 1024 * 1024)
        if live:
            payload["live"] = base64.b64encode(live).decode()
        if arena:
            progress = read("result.progress.json", limit=4097)
            if len(progress) > 4096:
                raise ValueError("Arena progress exceeds limit")
            if progress:
                payload["arena_progress"] = base64.b64encode(progress).decode()
        result = self.request(f"/jobs/{job['id']}/update", payload, job)
        offsets.update({k: result[k] for k in ("log_offset", "events_offset") if k in result})
        if result['continue'] and not arena:
            from opendpd.services.model_download import MAX_MODEL_BYTES, MODEL_FILE, MODEL_META
            metadata = read(MODEL_META, limit=4096)
            if metadata:
                info = json.loads(metadata)
                if info['sha256'] != offsets.get('checkpoint_sha256'):
                    model = read(MODEL_FILE, limit=MAX_MODEL_BYTES + 1)
                    if len(model) <= MAX_MODEL_BYTES and hashlib.sha256(model).hexdigest() == info['sha256']:
                        result = self.request(f"/jobs/{job['id']}/checkpoint", {
                            'sha256': info['sha256'], 'epoch': info['epoch'], 'data': base64.b64encode(model).decode(),
                        }, job)
                        offsets['checkpoint_sha256'] = info['sha256']
        return result["continue"]

    def run(self, job):
        kind = job.get("kind", "run")
        if (kind not in {"run", "arena"}
                or not re.fullmatch(r"[a-f0-9]{32}", job["id"])
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", job["run_id"])
                or not math.isfinite(job["expires_at"])):
            raise ValueError("invalid GPU job")
        seconds = container_timeout_seconds(kind, job["expires_at"])
        if seconds <= 0:
            return
        name = "opendpd-gpu-" + job["id"]
        root = self.root / job["id"]
        root.mkdir(mode=0o700)
        process = None
        try:
            unpack(self.request(f"/jobs/{job['id']}/input", job=job), root, input_run_id=job['run_id'], kind=kind)
            run = root / "runs" / job["run_id"]
            (run / "logs").mkdir(exist_ok=True)
            for path in [root, *root.rglob("*")]:
                os.chown(path, 65532, 65532)
            offsets = {"log_offset": 0, "events_offset": 0}
            if not self.update(job, root, offsets):
                return
            with (run / "logs" / "worker.log").open("wb") as log:
                command = container_command(self.image, name, root, job["run_id"], seconds, kind)
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                cancelled = False
                while process.poll() is None:
                    if stopping or time.time() >= job["expires_at"] or not self.update(job, root, offsets):
                        cancelled = True
                        podman("kill", name, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        break
                    size = 0
                    for count, path in enumerate(root.rglob("*")):
                        if path.is_symlink():
                            raise RuntimeError("GPU workspace links are forbidden")
                        size += path.stat(follow_symlinks=False).st_size
                        if count > 4096 or size > MAX_BYTES:
                            raise RuntimeError("GPU workspace storage limit exceeded")
                    time.sleep(2)
                code = process.wait(timeout=15)
            # Full final logs/events are an atomic extension of their streamed prefix.
            podman("rm", "--ignore", "-f", name, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            outputs = ([run / "result.json", run / "result.progress.json", run / "logs" / "worker.log"]
                       if kind == "arena" else None)
            # A container stopped before it wrote its result must still return its worker log.
            data = pack(root, outputs, subtree=f"runs/{job['run_id']}", missing_ok=kind == "arena")
            self.request(f"/jobs/{job['id']}/result", data, job, 3 if cancelled else 0 if code == 0 else 1)
        finally:
            subprocess.run(["/usr/bin/podman", "rm", "-f", name], timeout=20,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if process:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
            shutil.rmtree(root)

    def loop(self):
        cleanup_containers()
        # Probe cold-cache forward AND backward under the actual job sandbox.
        # A tensor allocation alone cannot detect a missing Triton toolchain.
        subprocess.run(
            [*container_options(self.image, "opendpd-gpu-probe", 60),
             "--entrypoint=python", self.image, "-P", "-m", "opendpd.web.gpu_probe"],
            check=True, timeout=75, stdout=subprocess.DEVNULL,
        )
        arena_protocol_sha256 = arena_capability(self.image)
        for path in self.root.iterdir():
            if path.is_dir() and re.fullmatch(r"[a-f0-9]{32}", path.name):
                shutil.rmtree(path)
        while not stopping:
            try:
                self.publish_resources()
                gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits", "--id=0"], check=True, capture_output=True, text=True, timeout=10).stdout.strip()
                name, free = gpu.rsplit(",", 1)
                if int(free.strip()) >= 4096:
                    job = self.request("/poll", {"name": name,
                                                "arena_protocol_sha256": arena_protocol_sha256})["job"]
                    if job:
                        self.run(job)
            except Exception as error:
                # Do not log payloads, bearer capabilities, paths or user data.
                print("GPU agent operation failed:", type(error).__name__, flush=True)
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()
    if args.cleanup:
        cleanup_containers()
        return
    root = Path(os.environ.get("OPENDPD_GPU_ROOT", "/run/opendpd-gpu"))
    if root.is_symlink() or not root.is_absolute():
        raise ValueError("GPU root must be a dedicated absolute tmpfs")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    filesystem = subprocess.run(["findmnt", "-n", "-o", "FSTYPE", "--target", str(root)], check=True, capture_output=True, text=True).stdout.strip()
    if filesystem != "tmpfs":
        raise ValueError("GPU workspace must be on tmpfs; user data must not enter persistent storage")
    agent = Agent(root, Path(os.environ["OPENDPD_GPU_TOKEN_FILE"]).read_text(encoding="utf-8").strip(), os.environ["OPENDPD_GPU_IMAGE"],
                  int(os.environ.get("OPENDPD_GPU_PORT", "18765")))
    def stop(*_):
        global stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    agent.resources.start()
    try:
        agent.loop()
    finally:
        agent.resources.stop()


if __name__ == "__main__":
    main()
