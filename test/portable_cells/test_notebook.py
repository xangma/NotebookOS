"""Exercise the IPython extension across the Jupyter wire protocol."""

import json
import os
from pathlib import Path
import sys

import pytest
from jupyter_client import KernelManager

import notebookos_cells


@pytest.fixture
def notebook(tmp_path, monkeypatch):
    config = tmp_path / "cells.json"
    config.write_text(json.dumps({"backend": "local", "device": "cpu"}))
    configured = os.environ.get("NOTEBOOKOS_TEST_CONFIG", str(config))
    monkeypatch.setenv("NOTEBOOKOS_CELL_CONFIG", configured)
    # Start from an empty directory, using the package selected by this environment.
    package_dir = str(Path(notebookos_cells.__file__).resolve().parents[1])
    current_path = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (package_dir, current_path))))
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    manager.start_kernel(cwd=str(tmp_path))
    client = manager.blocking_client()
    client.start_channels()
    try:
        client.wait_for_ready(timeout=45)

        def execute(source):
            messages = []
            reply = client.execute_interactive(source, timeout=180, output_hook=messages.append)
            content = reply["content"]
            assert content["status"] == "ok", "\n".join(content.get("traceback", []))
            return "".join(m["content"]["text"] for m in messages if m["msg_type"] == "stream")

        execute("%load_ext notebookos_cells")
        yield execute
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)


def test_two_cells_in_one_live_notebook(notebook):
    notebook("import os\noriginal_kernel = os.getpid()\nx = 20")
    assert "first worker" in notebook("%%gpu --in x --out y\nprint('first worker')\ny = x + 1")
    notebook("assert y == 21 and os.getpid() == original_kernel")
    notebook("%%gpu --in y --out z\nassert 'x' not in globals()\nz = y * 2")
    notebook("assert z == 42 and x == 20 and os.getpid() == original_kernel")


@pytest.mark.skipif(os.environ.get("NOTEBOOKOS_TEST_CUDA") != "1", reason="requires a CUDA worker")
def test_cuda_tensor_round_trip_in_cpu_kernel(notebook):
    notebook("import os, torch\nkernel_pid = os.getpid()\nx = torch.arange(4, dtype=torch.float64)\n"
             "assert not torch.cuda.is_initialized()")
    first = notebook("%%gpu --in x --out y checkpoint\nimport torch\nassert x.is_cuda\n"
                     "y = x.square()\ncheckpoint = {'weight': x + 2}\n"
                     "print(torch.cuda.get_device_name(x.device))")
    assert first.strip()
    notebook("assert not torch.cuda.is_initialized() and y.device.type == 'cpu'\n"
             "assert torch.equal(y, x.square()) and checkpoint['weight'].device.type == 'cpu'")
    notebook("%%gpu --in y checkpoint --out z\nassert y.is_cuda and checkpoint['weight'].is_cuda\n"
             "z = y + checkpoint['weight']")
    notebook("assert z.device.type == 'cpu' and torch.equal(z, torch.tensor([2., 4., 8., 14.]))\n"
             "assert os.getpid() == kernel_pid and not torch.cuda.is_initialized()")
