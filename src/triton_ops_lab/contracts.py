"""Metadata guards for explicitly bound inference callables."""


def tensor_signature(tensor):
    return (
        tensor.data_ptr(),
        tuple(tensor.shape),
        tensor.stride(),
        tensor.dtype,
        tensor.device,
        tensor.requires_grad,
    )


class BoundTensorGuard:
    def __init__(self, tensors):
        self.tensors = tuple(tensors)
        self.signatures = tuple(tensor_signature(t) for t in self.tensors)
        self._pairs = tuple(zip(self.tensors, self.signatures, strict=True))

    def check(self):
        for t, sig in self._pairs:
            if (
                t.data_ptr() != sig[0]
                or t.shape != sig[1]
                or t.stride() != sig[2]
                or t.dtype != sig[3]
                or t.device != sig[4]
                or t.requires_grad != sig[5]
            ):
                raise RuntimeError(
                    "Bound tensor metadata/storage changed; prepare the callable again"
                )
