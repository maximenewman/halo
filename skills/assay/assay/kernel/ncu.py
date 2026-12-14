"""Nsight Compute for the `profile` op, CPU side: the metric set the model sees, the CSV parser and the one-line
bottleneck label. Every name here was checked against ncu 2026.1 on a Modal H100."""

H100_SMS = 132
# ncu metric: the name the model sees.
METRICS = {
    "gpu__time_duration.sum": "duration_ns",
    "launch__registers_per_thread": "registers_per_thread",
    "launch__shared_mem_per_block_dynamic": "shared_mem_dynamic_bytes",
    "launch__shared_mem_per_block_static": "shared_mem_static_bytes",
    "launch__block_size": "block_size",
    "launch__grid_size": "grid_size",
    "launch__occupancy_limit_registers": "blocks_per_sm_limit_registers",
    "launch__occupancy_limit_shared_mem": "blocks_per_sm_limit_shared_mem",
    "launch__occupancy_limit_warps": "blocks_per_sm_limit_warps",
    "sm__maximum_warps_per_active_cycle_pct": "theoretical_occupancy_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "achieved_occupancy_pct",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "compute_throughput_pct",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed": "memory_throughput_pct",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram_throughput_pct",
    "dram__bytes_read.sum": "dram_read_bytes",
    "dram__bytes_write.sum": "dram_write_bytes",
    "lts__t_sector_hit_rate.pct": "l2_hit_pct",
    "l1tex__t_sector_hit_rate.pct": "l1_hit_pct",
    "l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum": "local_spill_load_bytes",
    "l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum": "local_spill_store_bytes",
    "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active": "tensor_pipe_pct",
    "smsp__thread_inst_executed_per_inst_executed.ratio": "active_threads_per_instruction",
}
STALLS = (
    "long_scoreboard",
    "short_scoreboard",
    "barrier",
    "mio_throttle",
    "math_pipe_throttle",
    "wait",
    "lg_throttle",
    "not_selected",
    "membar",
    "dispatch_stall",
    "no_instruction",
    "branch_resolving",
    "tex_throttle",
    "drain",
)
STALL_METRIC = "smsp__average_warps_issue_stalled_{}_per_issue_active.ratio"


def parse_ncu(csv_text: str) -> list[dict]:
    """One dict per profiled kernel launch, keyed by the names in METRICS plus `stalls`."""
    lines = [line for line in csv_text.splitlines() if line.startswith('"')]
    if not lines:
        return []
    header = [h.strip('"') for h in lines[0].split('","')]
    col = {name: i for i, name in enumerate(header)}
    launches: dict[str, dict] = {}
    for line in lines[1:]:
        cells = [c.strip('"') for c in line.split('","')]
        launch = launches.setdefault(cells[col["ID"]], {"kernel": cells[col["Kernel Name"]][:120], "stalls": {}})
        metric, raw = cells[col["Metric Name"]], cells[col["Metric Value"]].replace(",", "")
        try:
            value = float(raw)
        except ValueError:
            continue
        if metric in METRICS:
            launch[METRICS[metric]] = value
        elif metric.startswith("smsp__average_warps_issue_stalled_"):
            reason = metric.removeprefix("smsp__average_warps_issue_stalled_").removesuffix("_per_issue_active.ratio")
            launch["stalls"][reason] = value
    return list(launches.values())


def bottleneck(m: dict) -> str:
    """One line naming what bounds the kernel, from its tier-2 metrics."""
    notes = []
    if m.get("local_spill_load_bytes", 0) + m.get("local_spill_store_bytes", 0) > 0:
        notes.append("registers spill to local memory")
    if m.get("grid_size", H100_SMS) < H100_SMS:
        notes.append(f"grid of {int(m['grid_size'])} blocks leaves SMs idle ({H100_SMS} SMs)")
    mem, comp, occ = (
        m.get("memory_throughput_pct", 0),
        m.get("compute_throughput_pct", 0),
        m.get("achieved_occupancy_pct", 0),
    )
    if mem >= 60 and mem >= comp:
        head = f"memory-bound: {mem:.0f}% of peak memory throughput"
    elif comp >= 60:
        head = f"compute-bound: {comp:.0f}% of peak compute throughput"
    else:
        limits = {k: m.get(f"blocks_per_sm_limit_{k}", 99) for k in ("registers", "shared_mem", "warps")}
        fit = min(limits.values())
        per_sm = m.get("grid_size", 0) / H100_SMS
        top = max(m.get("stalls", {}).items(), key=lambda kv: kv[1], default=("unknown", 0))
        limiter = (
            f"too few blocks: {per_sm:.1f} per SM where {int(fit)} fit, so split the work further"
            if per_sm < fit
            else f"limited by {min(limits, key=limits.get)}"
        )
        head = (
            f"latency-bound: memory {mem:.0f}% and compute {comp:.0f}% of peak, achieved occupancy {occ:.0f}% "
            f"({limiter}), top stall {top[0]}"
        )
    return "; ".join([head, *notes])
