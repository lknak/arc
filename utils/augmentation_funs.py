import torch


N_COLORS = 10


def idn(t):
    return t

class Rot90:
    def __init__(self, deg) -> None:
        self.p = deg // 90
    def __call__(self, t):
        return torch.rot90(t, self.p)

class Mirror:
    def __init__(self, dims) -> None:
        self.dims = dims if isinstance(dims, list) else [dims]
    def __call__(self, t):
        return torch.flip(t, self.dims)

class ColorShift:
    def __init__(self, seed=None) -> None:
        if seed is None:
            self.tgt = torch.randperm(N_COLORS)
        else:
            g = torch.Generator()
            g.manual_seed(seed)
            self.tgt = torch.randperm(N_COLORS, generator=g)

    def __call__(self, t):
        return self.tgt[t]
