"""Sample kernels from a model served by vLLM for every card in prompts.jsonl and write the grader's requests.
`python ablation_generate.py <model> prompts.jsonl replies.jsonl requests.jsonl [n] [max_tokens]`."""

import json
import re
import sys
import time

from vllm import LLM, SamplingParams

CODE_BLOCK = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)


def main() -> None:
    model, prompts_path, replies_path, requests_path = sys.argv[1:5]
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    max_tokens = int(sys.argv[6]) if len(sys.argv) > 6 else 16000
    rows = [json.loads(line) for line in open(prompts_path, encoding="utf-8")]
    llm = LLM(model=model, moe_backend="triton", gpu_memory_utilization=0.85, max_model_len=32768, seed=0)
    params = SamplingParams(n=n, temperature=1.0, top_p=1.0, max_tokens=max_tokens, seed=0)
    conversations = [[{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}] for r in rows]
    start = time.time()
    outputs = llm.chat(conversations, params, chat_template_kwargs={"reasoning_effort": "medium"}, use_tqdm=False)
    print(f"generated {len(rows)} x {n} in {time.time() - start:.0f} s")
    with open(replies_path, "w", encoding="utf-8") as replies, open(requests_path, "w", encoding="utf-8") as requests:
        for row, output in zip(rows, outputs, strict=True):
            prompt_tokens = len(output.prompt_token_ids)
            for i, completion in enumerate(output.outputs):
                blocks = CODE_BLOCK.findall(completion.text)
                truncated = completion.finish_reason == "length"
                code = blocks[-1] if blocks and not truncated else None
                episode = f"{row['variant']}/{row['task_id']}/{i}"
                replies.write(json.dumps({
                    "episode": episode, "task_id": row["task_id"], "variant": row["variant"], "i": i,
                    "prompt_tokens": prompt_tokens, "completion_tokens": len(completion.token_ids),
                    "finish": completion.finish_reason, "has_code": code is not None, "text": completion.text,
                }) + "\n")
                if code is not None:
                    requests.write(json.dumps({
                        "op": "bench", "task_id": row["task_id"], "kernel_src": code, "language": "triton",
                        "episode": episode,
                    }) + "\n")


if __name__ == "__main__":
    main()
