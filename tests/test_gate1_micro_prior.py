"""Point test for the static micro prior's zero-PyTorch client ABI."""

import hashlib
import struct

import pytest

from oegproc.material import MicroPrior


def test_micro_prior_samples_verified_bundle():
    def triangle(scale):
        return [scale if row == col else 0.5 if col == 0 else 0.0
                for row in range(7) for col in range(row + 1)]

    bins = b"".join(struct.pack("<57f", .25, *triangle(i + 1), *triangle(i + 2)) for i in range(6))
    header = struct.pack("<8sIII12x32s", b"OEGPRIOR", 0x00040000, 64 + len(bins), 1,
                         hashlib.sha256(bins).digest())
    prior = MicroPrior(header + bins)
    z = (1.0,) * 7
    assert prior.sample(5, 0.0, z) == (6.0, *(6.5,) * 6)
    assert prior.sample(5, 0.25, z) == (7.0, *(7.5,) * 6)
    with pytest.raises(ValueError, match="SHA-256"):
        MicroPrior(header + bins[:-1] + bytes((bins[-1] ^ 1,)))
    with pytest.raises(ValueError, match="status"):
        prior.sample(0, 1.0, z)
