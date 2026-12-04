import argparse
import json
import keyword
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

from IPython.core.error import UsageError
from IPython.core.magic import Magics, cell_magic, magics_class, no_var_expand

from . import backends, worker


class _Arguments(argparse.ArgumentParser):
    def error(self, message):
        raise UsageError(f"{self.prog}: {message}")


def _parse_names(line):
    parser = _Arguments(prog="%%gpu", allow_abbrev=False, add_help=False)
    parser.add_argument("--in", dest="inputs", action="extend", nargs="+", default=[])
    parser.add_argument("--out", dest="outputs", action="extend", nargs="+", default=[])
    try:
        args = parser.parse_args(shlex.split(line))
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    for names in (args.inputs, args.outputs):
        for name in names:
            if not name.isidentifier() or keyword.iskeyword(name) or name.startswith("__") or name == "device":
                raise UsageError(f"Invalid or reserved GPU cell variable name: {name}")
        if len(set(names)) != len(names):
            raise UsageError("Each input and output name may appear once per list")
    return args


@magics_class
class GPUCells(Magics):
    @no_var_expand
    @cell_magic
    def gpu(self, line, cell):
        """Execute Python with named inputs and atomically publish named outputs.

        Example: %%gpu --in samples labels --out prediction
        The worker supplies the configured device ('cpu', 'cuda', or 'cuda:N'). Import libraries
        inside the cell. Variables not listed as outputs stay in the worker.
        """
        args = _parse_names(line)
        namespace = self.shell.user_ns
        missing = [name for name in args.inputs if name not in namespace]
        if missing:
            raise NameError(f"Missing GPU cell input(s): {', '.join(missing)}")

        config = backends.load_config()
        with tempfile.TemporaryDirectory(prefix="notebookos-cell-", dir=config.workspace) as run:
            directory = Path(run)
            shutil.copyfile(worker.__file__, directory / "worker.py")
            (directory / "cell.py").write_text(cell, encoding="utf-8")
            request = {"inputs": args.inputs, "outputs": args.outputs}
            (directory / "request.json").write_text(json.dumps(request), encoding="utf-8")
            worker.write_values(directory / "inputs.zip", {name: namespace[name] for name in args.inputs})
            logs = backends.run_worker(directory, config)
            if logs:
                print(logs, end="" if logs.endswith("\n") else "\n", file=sys.stdout)
            values = worker.read_values(directory / "outputs.zip", args.outputs, "cpu")
        namespace.update(values)
