import json
import subprocess
import sys
from collections import OrderedDict
from types import SimpleNamespace

import pytest
from IPython.core.error import UsageError
from IPython.core.interactiveshell import InteractiveShell
from traitlets.config import Config

from notebookos_cells import backends, worker


@pytest.fixture
def shell(tmp_path, monkeypatch):
    def run_worker(directory, config):
        assert directory.parent == tmp_path
        assert directory.stat().st_mode & 0o077 == 0
        completed = subprocess.run(
            [sys.executable, str(directory / "worker.py"), str(directory), config.device],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        if completed.returncode:
            raise RuntimeError(completed.stdout)
        return completed.stdout

    monkeypatch.setattr(backends, "load_config", lambda: SimpleNamespace(workspace=tmp_path, device="cpu"))
    monkeypatch.setattr(backends, "run_worker", run_worker)
    config = Config()
    config.HistoryManager.enabled = False
    instance = InteractiveShell(user_ns={}, ipython_dir=str(tmp_path / "ipython"), config=config)
    instance.run_line_magic("load_ext", "notebookos_cells")
    return instance


def test_real_magic_with_multiple_inputs_outputs_and_logs(shell, tmp_path, capsys):
    shell.user_ns.update(a=3, b={"numbers": [4], "value": None})
    shell.run_cell_magic(
        "gpu", "--in a b --out a --out result",
        "import sys\nassert 'torch' not in sys.modules\na += b['numbers'][0]\n"
        "result = {'device': device, 'value': b['value']}\nprint('progress')",
    )
    assert shell.user_ns["a"] == 7
    assert shell.user_ns["result"] == {"device": "cpu", "value": None}
    assert "progress" in capsys.readouterr().out
    assert not list(tmp_path.glob("notebookos-cell-*"))


@pytest.mark.parametrize("last_line", [
    "raise RuntimeError('failed cell')",
    "del result",
    "result = object()",
])
def test_failed_worker_keeps_all_cpu_variables(shell, tmp_path, last_line):
    original = [3]
    shell.user_ns.update(value=original, result=17)
    with pytest.raises(RuntimeError):
        shell.run_cell_magic(
            "gpu", "--in value --out value result",
            f"value.append(9)\nresult = 4\n{last_line}",
        )
    assert shell.user_ns["value"] is original
    assert shell.user_ns["value"] == [3]
    assert shell.user_ns["result"] == 17
    assert not list(tmp_path.glob("notebookos-cell-*"))


def test_invalid_result_does_not_replace_cpu_state(shell, monkeypatch):
    def bad_result(directory, _config):
        worker.write_values(directory / "outputs.zip", {"first": 42, "other": 3})
        return ""

    monkeypatch.setattr(backends, "run_worker", bad_result)
    shell.user_ns["first"] = 2
    with pytest.raises(ValueError, match="names"):
        shell.run_cell_magic("gpu", "--out first second", "first = second = 7")
    assert shell.user_ns["first"] == 2
    assert "second" not in shell.user_ns


def test_invalid_inputs_do_not_submit_work(shell, monkeypatch):
    monkeypatch.setattr(backends, "run_worker", lambda *_: pytest.fail("unexpected submission"))
    with pytest.raises(NameError, match="missing_variable"):
        shell.run_cell_magic("gpu", "--in missing_variable", "pass")
    with pytest.raises(UsageError, match="reserved"):
        shell.run_cell_magic("gpu", "--out device", "pass")
    with pytest.raises(UsageError, match="once"):
        shell.run_cell_magic("gpu", "--out same same", "pass")


def test_tensor_and_state_dict_roundtrip(shell):
    torch = pytest.importorskip("torch")
    weight = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).t()
    state = OrderedDict(weight=weight, scalar=torch.tensor(4), empty=torch.empty(2, 0))
    state._metadata = OrderedDict([("", {"version": 1})])
    shell.user_ns.update(state=state, optimizer={"state": {0: {"value": torch.tensor(9)}}})
    shell.run_cell_magic(
        "gpu", "--in state optimizer --out state optimizer",
        "assert str(state['weight'].device) == device\nstate['weight'] += 1\n"
        "optimizer['state'][0]['value'] += 2",
    )
    updated = shell.user_ns["state"]
    assert isinstance(updated, OrderedDict)
    assert updated._metadata == state._metadata
    assert updated["weight"].dtype == torch.bfloat16
    assert torch.equal(updated["weight"], weight + 1)
    assert updated["weight"].device.type == "cpu"
    assert updated["empty"].shape == (2, 0)
    assert updated["scalar"].item() == 4
    assert shell.user_ns["optimizer"]["state"][0]["value"].item() == 11


@pytest.mark.parametrize("fail", [False, True])
def test_worker_claim_prevents_duplicate_execution(tmp_path, fail):
    side_effect = tmp_path / "events"
    worker.write_values(tmp_path / "inputs.zip", {"events": str(side_effect)})
    (tmp_path / "request.json").write_text(json.dumps({"inputs": ["events"], "outputs": []}))
    source = "with open(events, 'a') as f:\n    f.write('x')\n"
    if fail:
        source += "raise RuntimeError('interrupted')\n"
    (tmp_path / "cell.py").write_text(source)
    if fail:
        with pytest.raises(RuntimeError, match="interrupted"):
            worker.run(tmp_path, "cpu")
        with pytest.raises(RuntimeError, match="already started"):
            worker.run(tmp_path, "cpu")
        assert not (tmp_path / "outputs.zip").exists()
    else:
        worker.run(tmp_path, "cpu")
        worker.run(tmp_path, "cpu")
        assert worker.read_values(tmp_path / "outputs.zip", [], "cpu") == {}
    assert side_effect.read_text() == "x"


def test_asynchronous_cuda_error_prevents_scalar_result(tmp_path, monkeypatch):
    def sync(device):
        assert device == "cuda:2"
        raise RuntimeError("asynchronous CUDA error")

    cuda = SimpleNamespace(is_initialized=lambda: True, synchronize=sync)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    worker.write_values(tmp_path / "inputs.zip", {})
    (tmp_path / "request.json").write_text(json.dumps({"inputs": [], "outputs": ["scalar"]}))
    (tmp_path / "cell.py").write_text("scalar = 7")
    with pytest.raises(RuntimeError, match="asynchronous CUDA error"):
        worker.run(tmp_path, "cuda:2")
    assert not (tmp_path / "outputs.zip").exists()
