"""IPython extension for running cells on an on-demand worker."""


def load_ipython_extension(ipython):
    from .magic import GPUCells

    ipython.register_magics(GPUCells)
