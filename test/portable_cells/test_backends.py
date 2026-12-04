import json
import os
from pathlib import Path
import sys
import time

import pytest

from notebookos_cells import backends


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    template = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"namespace": "research", "labels": {"team": "example"}},
        "spec": {"template": {"spec": {
            "schedulerName": "site-scheduler",
            "containers": [{"name": "worker", "image": "example/python",
                            "resources": {"limits": {"example.org/slot": "1"}}}],
        }}},
    }
    (tmp_path / "job.json").write_text(json.dumps(template))
    (tmp_path / "settings.json").write_text(json.dumps({
        "backend": "kubernetes", "job_template": "job.json", "device": "cpu",
        "workspace": ".", "worker_workspace": "/scratch", "context": "test-cluster",
    }))
    monkeypatch.setenv("NOTEBOOKOS_CELL_CONFIG", str(tmp_path / "settings.json"))
    directory = tmp_path / "cell-a"
    directory.mkdir()
    return directory, backends.load_config()


def test_job_preserves_site_resources_and_translates_workspace(cluster):
    directory, config = cluster
    job = backends._job(directory, config, "abc")
    spec = job["spec"]
    pod = spec["template"]["spec"]
    assert job["metadata"]["labels"] == {"team": "example", "notebookos.io/cell-run": "abc"}
    assert pod["schedulerName"] == "site-scheduler"
    assert pod["containers"][0]["resources"]["limits"] == {"example.org/slot": "1"}
    assert pod["containers"][0]["args"] == ["/scratch/cell-a/worker.py", "/scratch/cell-a", "cpu"]
    assert (spec["backoffLimit"], pod["restartPolicy"], pod["automountServiceAccountToken"]) == (0, "Never", False)
    with pytest.raises(ValueError):
        backends._job(directory.parent.parent, config, "bad")


@pytest.mark.parametrize("scenario", ["complete", "worker failed", "interrupted", "ambiguous create"])
def test_kubernetes_releases_its_own_job_even_on_failure(monkeypatch, cluster, scenario):
    directory, config = cluster
    calls = []

    def kubectl(base, *args, **options):
        assert base == ["kubectl", "--namespace", "research", "--context", "test-cluster"]
        calls.append(args)
        if args[0] == "create" and scenario == "ambiguous create":
            raise backends.WorkerError("lost create response")
        if args[0] == "get":
            if scenario == "interrupted":
                raise KeyboardInterrupt()
            condition = "Complete" if scenario == "complete" else "Failed"
            return json.dumps({"status": {"conditions": [
                {"type": condition, "status": "True", "reason": "TestReason"}
            ]}})
        if args[0] == "logs":
            return "cell output"
        return ""

    monkeypatch.setattr(backends, "_kubectl", kubectl)
    if scenario == "complete":
        assert backends.run_worker(directory, config) == "cell output"
    elif scenario == "interrupted":
        with pytest.raises(KeyboardInterrupt):
            backends.run_worker(directory, config)
    else:
        with pytest.raises(backends.WorkerError, match="TestReason|lost create response"):
            backends.run_worker(directory, config)
    assert [args[0] for args in calls].count("create") == 1
    assert calls[-1][0:3] == ("delete", "jobs", "-l")
    assert calls[-1][3].startswith("notebookos.io/cell-run=")
    assert "--cascade=foreground" in calls[-1]


def test_local_uses_current_python_and_does_not_hide_worker_errors(tmp_path):
    runner = tmp_path / "worker.py"
    runner.write_text("import sys\nprint(sys.executable)\n")
    config = backends.WorkerConfig(device="cpu")
    assert Path(backends.run_worker(tmp_path, config).strip()) == Path(sys.executable)
    runner.write_text("raise ValueError('cell failed')\n")
    with pytest.raises(backends.WorkerError, match="cell failed"):
        backends.run_worker(tmp_path, config)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_successful_local_cell_releases_background_children(tmp_path):
    marker = tmp_path / "child-survived"
    child = f"import time, pathlib; time.sleep(0.5); pathlib.Path({str(marker)!r}).touch()"
    (tmp_path / "worker.py").write_text(
        f"import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', {child!r}])\n"
    )
    backends.run_worker(tmp_path, backends.WorkerConfig(device="cpu"))
    time.sleep(0.8)
    assert not marker.exists()
