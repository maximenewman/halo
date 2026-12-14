"""Day-0 check: does a vendored Helion import and run on H100 inside the Halo image?
python helion_probe.py <vendor_dir>   (vendor_dir holds helion/ and filecheck/)"""
import json, os, sys, time, traceback

vendor = os.path.abspath(sys.argv[1])
sys.path.insert(0, vendor)
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "triton-" + os.path.basename(vendor)))
report = {"vendor": os.path.basename(vendor)}

import torch, triton
report.update(torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__,
              gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
try:
    import helion
    import helion.language as hl
    report["helion"] = getattr(helion, "__version__", "?")
    report["helion_file"] = helion.__file__
except Exception:
    report["import_error"] = traceback.format_exc()[-2000:]
    print(json.dumps(report, indent=1)); sys.exit(0)


def make_kernel(fn):
    """A kernel with autotuning off, under whichever setting name this version knows."""
    for kw in ({"autotune_effort": "none"}, {"use_default_config": True}):
        try:
            return helion.kernel(**kw)(fn), kw
        except TypeError:
            continue
    return helion.kernel(fn), {}


def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out


def softmax(x: torch.Tensor) -> torch.Tensor:
    n, _m = x.size()
    out = torch.empty_like(x)
    for tile_n in hl.tile(n):
        out[tile_n, :] = torch.nn.functional.softmax(x[tile_n, :], dim=1)
    return out


def bench(fn, *args, iters=100):
    for _ in range(10):
        fn(*args)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(*args); b.record(); torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    times.sort()
    return times[len(times) // 2]


cases = {
    "add": (add, lambda: (torch.randn(1 << 24, device="cuda", dtype=torch.bfloat16),
                          torch.randn(1 << 24, device="cuda", dtype=torch.bfloat16)), lambda x, y: x + y),
    "softmax": (softmax, lambda: (torch.randn(8192, 4096, device="cuda", dtype=torch.bfloat16),),
                lambda x: torch.softmax(x, dim=1)),
}
for name, (fn, make, ref) in cases.items():
    entry = {}
    try:
        kern, kw = make_kernel(fn)
        entry["settings"] = kw
        args = make()
        t0 = time.time(); out = kern(*args); torch.cuda.synchronize(); entry["first_call_s"] = round(time.time() - t0, 2)
        want = ref(*[a.double() for a in args])
        entry["max_abs_err"] = float((out.double() - want).abs().max())
        entry["ms_helion"] = round(bench(kern, *args), 4)
        entry["ms_eager"] = round(bench(ref, *args), 4)
        entry["speedup"] = round(entry["ms_eager"] / entry["ms_helion"], 3)
        try:
            entry["triton_code_lines"] = len(kern.bind(args).to_triton_code().splitlines())
        except Exception as e:
            entry["triton_code"] = f"unavailable: {type(e).__name__}"
    except Exception:
        entry["error"] = traceback.format_exc()[-2500:]
    report[name] = entry
print(json.dumps(report, indent=1))
