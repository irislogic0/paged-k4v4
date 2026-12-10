import json
import os
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import k4v4_attention.hf_attention
from k4v4_attention.hf_cache import K4V4DynamicCache

def build_haystack(target_tokens: int, needle: str, depth_ratio: float, tokenizer) -> str:
    filler = (
        "The quarterly engineering report outlines system reliability, distributed caching strategies, "
        "and memory bandwidth utilization across multi-tenant GPU clusters. "
    )
    filler_tokens = tokenizer.encode(filler, add_special_tokens=False)
    repeats = max(1, target_tokens // len(filler_tokens))
    blocks = [filler] * repeats
    insert_idx = min(len(blocks), max(0, int(len(blocks) * depth_ratio)))
    blocks.insert(insert_idx, f"\n[CRITICAL RECORD]: {needle}\n")
    return "".join(blocks)

def run_niah_benchmark(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    context_lengths=(1024, 2048, 4096),
    depths=(0.1, 0.5, 0.9),
    output_json: str = "benchmarks/niah_results.json",
):
    print(f"[BENCHMARK] Loading {model_name} on {torch.cuda.get_device_name(0)}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    needle = "The secret authorization override code for Sector 7 is OMEGA-9472."
    question = "\n\nQuestion: What is the exact secret authorization override code for Sector 7? Answer with the code only.\nAnswer:"

    results = {"model": model_name, "gpu": torch.cuda.get_device_name(0), "runs": []}

    for backend in ["sdpa", "paged_k4v4"]:
        print(f"\n=== Testing backend: {backend.upper()} ===")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="cuda",
            attn_implementation=backend,
        )
        model.eval()

        correct = 0
        total = 0

        for ctx_len in context_lengths:
            for depth in depths:
                haystack = build_haystack(ctx_len, needle, depth, tokenizer)
                prompt = haystack + question
                inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
                actual_tokens = inputs["input_ids"].shape[1]

                t0 = time.perf_counter()
                with torch.no_grad():
                    gen_kwargs = {"max_new_tokens": 20, "do_sample": False}
                    if backend == "paged_k4v4":
                        gen_kwargs["past_key_values"] = K4V4DynamicCache()
                    out = model.generate(**inputs, **gen_kwargs)
                elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

                answer = tokenizer.decode(out[0][actual_tokens:], skip_special_tokens=True).strip()
                hit = "OMEGA-9472" in answer
                correct += int(hit)
                total += 1
                peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)

                print(
                    f"  ctx={actual_tokens:4d} tok | depth={depth:.1f} | "
                    f"hit={'PASS' if hit else 'FAIL'} | time={elapsed_ms:7.1f} ms | "
                    f"VRAM={peak_vram_mb} MB | ans='{answer[:35]}'"
                )
                results["runs"].append({
                    "backend": backend,
                    "tokens": actual_tokens,
                    "depth": depth,
                    "hit": hit,
                    "latency_ms": elapsed_ms,
                    "peak_vram_mb": peak_vram_mb,
                })

        acc = round((correct / total) * 100, 1)
        print(f"--> {backend.upper()} Accuracy: {correct}/{total} ({acc}%)")
        del model
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Full benchmark results saved to {output_json}")

if __name__ == "__main__":
    run_niah_benchmark()
