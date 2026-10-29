from ragbench.profiling import MemorySampler


def test_sampler_reports_growth_over_start():
    with MemorySampler(interval=0.01) as mem:
        block = bytearray(64 * 2**20)
        block[::4096] = b"x" * len(block[::4096])  # touch pages so RSS really grows
    assert mem.start_mb > 0
    assert mem.peak_mb >= mem.start_mb
    assert mem.growth_mb >= 50
    del block
