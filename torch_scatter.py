
def scatter(*args, **kwargs):
    raise ImportError(
        "torch_scatter is only needed for point-cloud / visual navigation models. "
        "It is not needed for gridworld CALVINConv2d."
    )
