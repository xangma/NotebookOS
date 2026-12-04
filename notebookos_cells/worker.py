"""Execute one staged Python cell. This file also runs outside the installed package."""

import json
import math
import os
import re
import sys
import tempfile
import zipfile
from collections import OrderedDict
from pathlib import Path


TENSOR_DTYPES = frozenset(
    "bool uint8 int8 int16 int32 int64 float16 bfloat16 float32 float64 complex64 complex128".split()
)


def validate_device(device):
    if not isinstance(device, str) or re.fullmatch(r"cpu|cuda(?::(?:0|[1-9][0-9]*))?", device) is None:
        raise ValueError("GPU cell device must be cpu, cuda, or cuda:N")


def _encode(value, archive):
    kind = type(value)
    if kind is float and not math.isfinite(value):
        return {"type": "float", "value": str(value)}
    if value is None or kind in (str, int, float, bool):
        return value
    if kind is list:
        return [_encode(item, archive) for item in value]
    if kind is tuple:
        return {"type": "tuple", "items": [_encode(item, archive) for item in value]}
    if kind in (dict, OrderedDict):
        items = []
        for key, item in value.items():
            if type(key) not in (int, str):
                raise TypeError("GPU cell mapping keys must be strings or integers")
            items.append([key, _encode(item, archive)])
        node = {"type": "ordered" if kind is OrderedDict else "dict", "items": items}
        if kind is OrderedDict and hasattr(value, "_metadata"):
            node["metadata"] = _encode(value._metadata, archive)
        return node

    torch = sys.modules.get("torch")
    if torch is None or kind not in (torch.Tensor, torch.nn.Parameter):
        raise TypeError(f"Unsupported GPU cell value of type {kind.__qualname__}")
    dtype = str(value.dtype).removeprefix("torch.")
    if dtype not in TENSOR_DTYPES or value.layout != torch.strided or value.is_meta:
        raise TypeError(f"Unsupported GPU cell tensor ({value.dtype}, {value.layout}, {value.device})")
    dense = value.detach().resolve_conj().resolve_neg().to("cpu").contiguous()
    octets = dense.reshape(-1).view(torch.uint8).numpy()
    index = len(archive.infolist())
    with archive.open(f"tensor-{index}", "w", force_zip64=True) as destination:
        destination.write(memoryview(octets))
    return {
        "type": "tensor", "index": index, "dtype": dtype, "shape": list(value.shape),
        "requires_grad": value.requires_grad, "parameter": kind is torch.nn.Parameter,
        "byteorder": sys.byteorder,
    }


def _decode(node, archive, device):
    if node is None or type(node) in (str, int, float, bool):
        return node
    if isinstance(node, list):
        return [_decode(item, archive, device) for item in node]
    kind = node["type"]
    if kind == "float" and node["value"] in ("nan", "inf", "-inf"):
        return float(node["value"])
    if kind == "tuple":
        return tuple(_decode(item, archive, device) for item in node["items"])
    if kind in ("dict", "ordered"):
        result = OrderedDict() if kind == "ordered" else {}
        for key, item in node["items"]:
            if type(key) not in (int, str) or key in result:
                raise ValueError("Invalid or duplicate GPU cell mapping key")
            result[key] = _decode(item, archive, device)
        if kind == "ordered" and "metadata" in node:
            result._metadata = _decode(node["metadata"], archive, device)
        return result
    if kind != "tensor" or node["dtype"] not in TENSOR_DTYPES:
        raise ValueError("Unrecognised GPU cell value type")

    import torch

    shape = node["shape"]
    if type(shape) is not list or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError("Invalid GPU cell tensor dimensions")
    if (type(node["index"]) is not int or type(node["requires_grad"]) is not bool
            or type(node["parameter"]) is not bool or node["byteorder"] != sys.byteorder):
        raise ValueError("Invalid GPU cell tensor metadata")
    dtype = getattr(torch, node["dtype"])
    info = archive.getinfo(f"tensor-{node['index']}")
    nbytes = math.prod(shape) * dtype.itemsize
    if info.compress_type != zipfile.ZIP_STORED or info.file_size != nbytes:
        raise ValueError("Tensor data disagrees with its GPU cell manifest")
    tensor = torch.empty(shape, dtype=dtype, device="cpu")
    # Read directly into tensor storage to avoid doubling a large model in host RAM.
    destination = memoryview(tensor.reshape(-1).view(torch.uint8).numpy())
    with archive.open(info) as source:
        position = 0
        while position < nbytes:
            count = source.readinto(destination[position:position + 1024 * 1024])
            if not count:
                raise ValueError("Incomplete GPU cell tensor data")
            position += count
    tensor = tensor.to(device)
    if node["parameter"]:
        return torch.nn.Parameter(tensor, requires_grad=node["requires_grad"])
    return tensor.requires_grad_(node["requires_grad"])


def write_values(path, values):
    """Commit a data-only bundle atomically after every named value has been encoded."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with zipfile.ZipFile(temporary, "w") as archive:
            manifest = _encode(values, archive)
            archive.writestr("values.json", json.dumps(manifest, allow_nan=False))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_values(path, names, device):
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo("values.json")
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError("Expected an uncompressed GPU cell manifest")
        values = _decode(json.loads(archive.read(info)), archive, device)
    if type(values) is not dict or set(values) != set(names):
        raise ValueError("GPU cell result names differ from the request")
    return values


def run(run_dir, device):
    validate_device(device)
    result = run_dir / "outputs.zip"
    try:
        (run_dir / "started").touch(exist_ok=False)
    except FileExistsError:
        if result.exists():
            return
        raise RuntimeError("This cell already started and is still running or was interrupted. "
                           "Its code will not be replayed automatically.") from None

    request = json.loads((run_dir / "request.json").read_text(encoding="utf-8"))
    source_path = run_dir / "cell.py"
    code = compile(source_path.read_text(encoding="utf-8"), str(source_path), "exec")
    namespace = read_values(run_dir / "inputs.zip", request["inputs"], device)
    namespace.update(__name__="__main__", device=device)
    exec(code, namespace)
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.synchronize(device if device.startswith("cuda") else None)
    missing = [name for name in request["outputs"] if name not in namespace]
    if missing:
        raise NameError(f"GPU cell did not define output(s): {', '.join(missing)}")
    write_values(result, {name: namespace[name] for name in request["outputs"]})


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python worker.py RUN_DIR cpu|cuda|cuda:N")
    run(Path(sys.argv[1]), sys.argv[2])
