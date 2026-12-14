"""Real gpt-oss-20b decode routing for MoE task inputs. Each sample is one MoE layer at one decode step of a 32-request
vLLM batch (`data/gptoss20b_decode_routing.json.gz`, `modal/vllm_moe_routing.py`): 32 tokens x top-4 expert ids, so
rows per expert carry the skew real traffic has (a hot expert near 19 rows at t = 32, against 5.4 on average).

The samples travel inside a task's `inputs_src` as one base-32 string, since the grader image ships only Python."""

import gzip
import json
from pathlib import Path

ROUTING_FILE = Path(__file__).parent / "data" / "gptoss20b_decode_routing.json.gz"
SOURCE_BATCH = "32"
DIGITS = "0123456789abcdefghijklmnopqrstuv"

# `make_inputs` code: t tokens' top-k ids from real samples. A sample gives 32 tokens; a larger t joins the same
# layer's next decode steps, the way one larger batch would route.
ROUTED_IDS = '''
ROUTES = "{routes}"
ROUTE_SAMPLES, ROUTE_TOKENS, ROUTE_K, ROUTE_STEPS = {samples}, {tokens}, {k}, {steps}


def routed_ids(t, seed):
    """[t, k] int32 expert ids from real decode routing; the seed picks the layer and the first step."""
    first = seed % ROUTE_SAMPLES
    layer, step = divmod(first, ROUTE_STEPS)
    need = -(-t // ROUTE_TOKENS)
    chunks = []
    for j in range(need):
        index = layer * ROUTE_STEPS + (step + j) % ROUTE_STEPS
        width = ROUTE_TOKENS * ROUTE_K
        chunks.append(ROUTES[index * width : (index + 1) * width])
    ids = [int(c, 32) for c in "".join(chunks)]
    return torch.tensor(ids, dtype=torch.int32, device="cuda").view(-1, ROUTE_K)[:t].contiguous()
'''


def routed_ids_source(layer_stride: int = 2) -> str:
    """The `routed_ids(t, seed)` helper with every `layer_stride`-th layer's samples embedded."""
    data = json.loads(gzip.decompress(ROUTING_FILE.read_bytes()))
    steps = data["batches"][SOURCE_BATCH]["topk_ids"]  # [steps][layers][tokens][k]
    layers = range(0, data["layers"], layer_stride)
    routes = "".join(DIGITS[e] for layer in layers for step in steps for token in step[layer] for e in token)
    tokens, k = len(steps[0][0]), data["top_k"]
    return ROUTED_IDS.format(routes=routes, samples=len(layers) * len(steps), tokens=tokens, k=k, steps=len(steps))
