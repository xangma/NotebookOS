"""Run one staged notebook cell locally or in an installation-defined Kubernetes Job."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path, PurePosixPath
import signal
import subprocess
import sys
import time
import uuid

from .worker import validate_device


@dataclass(frozen=True)
class WorkerConfig:
    backend: str = "local"
    device: str = "cuda"
    workspace: Path | None = None
    timeout_seconds: int = 300
    job_template: Path | None = None
    worker_workspace: str = "/work"
    worker_python: str = "python"
    context: str | None = None


class WorkerError(RuntimeError):
    """A cell worker could not be started, completed, or released."""


def load_config() -> WorkerConfig:
    """Read the configuration at call time so each kernel can select a backend."""
    filename = os.environ.get("NOTEBOOKOS_CELL_CONFIG")
    if not filename:
        return WorkerConfig()
    path = Path(filename).expanduser()
    settings = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError("The cell configuration must be a JSON object")
    for key in ("workspace", "job_template"):
        if key in settings:
            settings[key] = (path.parent / Path(settings[key]).expanduser()).resolve()
    config = WorkerConfig(**settings)
    if config.backend not in {"local", "kubernetes"}:
        raise ValueError("backend must be local or kubernetes")
    if type(config.timeout_seconds) is not int or config.timeout_seconds < 1:
        raise ValueError("timeout_seconds must be a positive integer")
    validate_device(config.device)
    if config.workspace is not None and not config.workspace.is_dir():
        raise ValueError(f"workspace must be an existing directory: {config.workspace}")
    if config.backend == "kubernetes":
        if config.workspace is None or config.job_template is None:
            raise ValueError("Kubernetes requires a workspace and a job_template")
        mount = PurePosixPath(config.worker_workspace)
        if not mount.is_absolute() or ".." in mount.parts:
            raise ValueError("worker_workspace must be an absolute container path")
    return config


_LOG_LIMIT = 64 * 1024


def _local(run_dir: Path, config: WorkerConfig) -> str:
    command = [sys.executable, str(run_dir / "worker.py"), str(run_dir), config.device]
    with (run_dir / "worker.log").open("w+b") as output:
        with subprocess.Popen(command, cwd=run_dir, stdin=subprocess.DEVNULL, stdout=output,
                              stderr=subprocess.STDOUT, start_new_session=(os.name == "posix")) as process:
            try:
                process.wait(timeout=config.timeout_seconds)
            finally:
                # A successful cell can leave background children holding GPU memory.
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                elif process.poll() is None:
                    process.kill()
        output.seek(max(0, output.tell() - _LOG_LIMIT))
        log = output.read().decode("utf-8", errors="replace")
    if process.returncode:
        raise WorkerError(f"Cell worker exited with status {process.returncode}\n{log}")
    return log


def _job(run_dir: Path, config: WorkerConfig, run_id: str) -> dict:
    job = json.loads(config.job_template.read_text(encoding="utf-8"))
    if (job.get("apiVersion"), job.get("kind")) != ("batch/v1", "Job"):
        raise ValueError("The Kubernetes template must be a batch/v1 Job")
    metadata = job.setdefault("metadata", {})
    if not metadata.get("namespace"):
        raise ValueError("Set metadata.namespace explicitly in the Job template")
    metadata.pop("generateName", None)
    metadata["name"] = f"notebook-cell-{run_id}"
    metadata.setdefault("labels", {})["notebookos.io/cell-run"] = run_id
    spec = job["spec"]
    spec.update(backoffLimit=0, completions=1, parallelism=1)
    # A crashed client can leave its in-progress worker behind. Bound its lifetime.
    spec["activeDeadlineSeconds"] = min(spec.get("activeDeadlineSeconds", config.timeout_seconds),
                                        config.timeout_seconds)
    spec["ttlSecondsAfterFinished"] = max(60, spec.get("ttlSecondsAfterFinished", 300))
    spec["template"].setdefault("metadata", {}).setdefault("labels", {})["notebookos.io/cell-run"] = run_id
    pod = spec["template"]["spec"]
    containers = pod.get("containers", [])
    if len(containers) != 1 or containers[0].get("name") != "worker" or not containers[0].get("image"):
        raise ValueError("The Job template must contain one named worker container with an image")
    pod.update(restartPolicy="Never", automountServiceAccountToken=False)
    remote = PurePosixPath(config.worker_workspace) / run_dir.relative_to(config.workspace).as_posix()
    containers[0].update(command=[config.worker_python], args=[str(remote / "worker.py"),
                                                              str(remote), config.device])
    return job


def _kubectl(base: list[str], *args: str, timeout: int = 15, body: str | None = None) -> str:
    command = [*base, f"--request-timeout={timeout}s", *args]
    result = subprocess.run(command, input=body, capture_output=True, text=True, errors="replace",
                            timeout=timeout + 5)
    if result.returncode:
        raise WorkerError(f"kubectl {args[0]} failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout


def _kubernetes(run_dir: Path, config: WorkerConfig) -> str:
    run_id = uuid.uuid4().hex
    job = _job(run_dir, config, run_id)
    name = job["metadata"]["name"]
    base = ["kubectl", "--namespace", job["metadata"]["namespace"]]
    if config.context:
        base.extend(["--context", config.context])
    deadline = time.monotonic() + config.timeout_seconds
    failure = None
    try:
        # Never replay a cell automatically after an ambiguous create or execution.
        _kubectl(base, "create", "-f", "-", body=json.dumps(job),
                 timeout=min(15, config.timeout_seconds))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise WorkerError(f"Cell Job {name} timed out after {config.timeout_seconds}s")
            status = json.loads(_kubectl(base, "get", "job", name, "-o", "json",
                                        timeout=min(15, math.ceil(remaining)))).get("status", {})
            conditions = {c["type"]: c for c in status.get("conditions", []) if c.get("status") == "True"}
            if "Complete" in conditions or "Failed" in conditions:
                break
            time.sleep(min(0.5, remaining))
        try:
            log = _kubectl(base, "logs", f"job/{name}", "-c", "worker", "--pod-running-timeout=2s",
                           f"--limit-bytes={_LOG_LIMIT}")
        except (OSError, WorkerError, subprocess.TimeoutExpired) as exc:
            log = f"Could not retrieve worker logs: {exc}"
        if "Failed" in conditions:
            reason = conditions["Failed"]
            raise WorkerError(f"Cell Job {name} failed: {reason.get('message') or reason.get('reason')}\n{log}")
        return log
    except BaseException as exc:
        failure = exc
        raise
    finally:
        # Foreground deletion waits for dependents even on cancellation or admission timeout.
        # The unique label also covers a create whose response was lost.
        try:
            _kubectl(base, "delete", "jobs", "-l", f"notebookos.io/cell-run={run_id}",
                     "--ignore-not-found", "--cascade=foreground", "--wait=true", "--timeout=40s", timeout=45)
        except (OSError, WorkerError, subprocess.TimeoutExpired) as cleanup_error:
            message = f"Could not confirm cleanup of Job {name} in {job['metadata']['namespace']}: {cleanup_error}"
            if failure is None:
                raise WorkerError(message) from cleanup_error
            failure.add_note(message)


def run_worker(run_dir: Path, config: WorkerConfig) -> str:
    """Return the worker's combined log on success, after releasing its execution resources."""
    run_dir = run_dir.resolve()
    if config.backend == "local":
        return _local(run_dir, config)
    if config.backend == "kubernetes":
        return _kubernetes(run_dir, config)
    raise ValueError(f"Unknown worker backend: {config.backend}")
