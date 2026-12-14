"""The DRAM bandwidth peak of the GPU a grade runs on, so roofline shares divide by the right hardware: spec-sheet
peaks by exact device name, None for any other device (its share is left empty, never guessed)."""

# Spec-sheet HBM bandwidth, bytes per second, keyed by torch.cuda.get_device_name() exactly: a variant such as an
# H100 NVL or a GH200 has its own peak, so a name not listed gets none.
DRAM_PEAK_BYTES_PER_S = {
    "NVIDIA H200": 4.8e12,
    "NVIDIA H100 80GB HBM3": 3.35e12,
    "NVIDIA H100 PCIe": 2.0e12,
    "NVIDIA B200": 8.0e12,
    "NVIDIA A100-SXM4-80GB": 2.039e12,
    "NVIDIA A100-SXM4-40GB": 1.555e12,
}


def dram_peak_bytes_per_s(device_name: str) -> float | None:
    """The table's peak for `device_name`, None when the name is not in it."""
    return DRAM_PEAK_BYTES_PER_S.get(device_name)
