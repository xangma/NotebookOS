# On-demand GPU cells for Jupyter

A CPU notebook can send one Python cell and named inputs to a fresh worker. The worker returns named outputs to the same live kernel and exits. Choose a local process on a GPU host or a Kubernetes Job with an installation-supplied image, device request and scheduling policy.

## Try it

From a checkout of this fork, install the extension in your Python 3.11+ notebook environment. Install compatible PyTorch and NumPy in both environments when transferring tensors.

```sh
python -m pip install ./notebookos_cells
```

Run each block in its own notebook cell.

```python
%load_ext notebookos_cells
import torch
samples = torch.arange(5, dtype=torch.float32)
```

```python
%%gpu --in samples --out squared
# The worker receives samples on the configured device.
squared = samples.square()
print(samples.device)
```

```python
assert squared.device.type == "cpu"
assert squared.tolist() == [0, 1, 4, 9, 16]
```

The default worker runs locally using the kernel's Python interpreter and device `cuda`. A CPU-only installation can exercise the same path by setting `NOTEBOOKOS_CELL_CONFIG` to a JSON file containing `{"backend":"local","device":"cpu"}`. An ordinary cell runs in the original kernel. Imports used by a worker belong inside its cell.

## Configure a Kubernetes installation

Mount a private, per-user workspace in the notebook and its workers. Both sides need the same files, ownership and permissions. Use storage that supports exclusive creation and atomic rename. An RWX volume can span nodes. RWO storage requires compatible placement. Set `NOTEBOOKOS_CELL_CONFIG` in the notebook environment to a JSON file like this one.

```json
{
  "backend": "kubernetes",
  "workspace": "/home/jovyan/cells",
  "worker_workspace": "/work",
  "job_template": "worker.json",
  "device": "cuda",
  "timeout_seconds": 300
}
```

The notebook needs `kubectl` on its PATH. An optional `context` selects a kubeconfig context and `worker_python` selects the Python executable inside the image. Relative workspace and template paths resolve from the config file.

Supply a `batch/v1` Job template. Replace the example namespace, image and claim with your own. This example requests a whole NVIDIA GPU. Fractional resources, queue labels, priorities and placement come from the site's Kubernetes installation. Add them under normal Job or pod template fields.

```json
{
  "apiVersion": "batch/v1",
  "kind": "Job",
  "metadata": {"namespace": "notebook-user"},
  "spec": {"template": {"spec": {
    "securityContext": {"runAsUser": 1000, "runAsGroup": 1000},
    "containers": [{
      "name": "worker",
      "image": "registry.example.org/notebooks/pytorch:cuda",
      "resources": {"limits": {"nvidia.com/gpu": "1"}},
      "volumeMounts": [{"name": "scratch", "mountPath": "/work"}]
    }],
    "volumes": [{"name": "scratch", "persistentVolumeClaim": {"claimName": "user-scratch"}}]
  }}}
}
```

The worker needs Python, the libraries imported by the cell, and a compatible framework/driver for device work. The extension stages its runner on the shared volume. A plain Python image suffices for a CPU scalar test. JupyterHub can mount each user's workspace and supply the configuration at spawn time. The single-user pod requests CPU and memory. Only the Job requests the device.

Use a per-user namespace and credentials scoped to creating, reading and deleting Jobs, reading pods and their logs. `kubectl logs job/...` also looks up pods by label. In multi-user installations, use admission policy to enforce permitted resources, images, service accounts, priorities, volumes and pod security. Notebook authors can run arbitrary Python and use whatever rights their notebook identity has. The worker runs without an automatically mounted API token. Configure an owner reference to the same-namespace notebook pod when suspended Jobs must be garbage-collected after an abrupt kernel/pod loss.

## State, failure and release

- `--in` and `--out` accept one or more names. Reusing a name in both lists replaces the notebook value only after every output has been read successfully. The worker supplies `device` as `cpu`, `cuda` or `cuda:N`.
- Supported values include Python strings, integers, floats, booleans, `None`, lists, tuples, dictionaries with string or integer keys, ordered state dictionaries and dense PyTorch tensors of common numerical dtypes. Transfer copies tensor values and preserves dtype, shape and the gradient flag. Autograd history, shared storage, live model objects, open files and module globals do not cross cells. To continue a model or optimiser, pass its state dictionary and recreate the object in the next cell.
- A cell holds its allocation from admission through execution. Completion releases the worker and copies outputs to CPU memory. Budget for queue time, cold starts and host storage for inputs and results. Eligible pending work can then use the freed capacity. Ordinary CPU cells never submit a Job.
- Worker output and errors are reported when execution finishes, with up to 64 KiB of combined logs. An exception or timeout keeps previous notebook values intact. The backend asks Kubernetes to delete the Job and its pods on completion, cancellation or error. A deadline and completed-Job TTL bound leftover work after a client failure. Time spent suspended before admission is subject to queue policy. The worker records an exclusive start marker on the shared filesystem and skips automatic replay after an interrupted execution. User-initiated reruns are new executions. External side effects performed by a cell remain the application's responsibility.
- The local backend uses a new process group on POSIX and terminates remaining members after the cell. On Windows its cleanup covers the direct worker process. For workloads that start detached services, use container isolation.

## Verify an installation

```sh
python -m pip install './notebookos_cells[test,tensors]'
python -m pytest -q test/portable_cells
```

The suite runs a live Jupyter kernel with two sequential workers. To exercise a configured Kubernetes backend or real CUDA worker, point the integration test at its config.

```sh
NOTEBOOKOS_TEST_CONFIG=/path/to/cells.json NOTEBOOKOS_TEST_CUDA=1 \
  python -m pytest -q test/portable_cells/test_notebook.py
```

For a capacity check, give a disposable queue or node one test device. Hold a cell in its worker and submit an independent Job requiring that device. Verify the Job waits, release the cell, then verify the independent Job runs and all cell pods disappear. On GPU hardware, verify that the second workload performs an actual device operation.
