import torch
from k4v4_attention.inference_api import K4V4InferenceEngine

def run_live_demo(model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
    prompt = "Explain in 3 concise bullet points why 4-bit KV-cache compression saves GPU memory for long contexts."
    print(f"=== DEMO OSZCZĘDNOŚCI VRAM I WYDAJNOŚCI ({model_name}) ===\n")

    # 1. Standard FP16
    fp16_eng = K4V4InferenceEngine(model_name=model_name, use_k4v4=False)
    res_fp16 = fp16_eng.generate(prompt, max_new_tokens=64)
    del fp16_eng
    torch.cuda.empty_cache()

    # 2. Paged-K4V4 (INT4)
    k4_eng = K4V4InferenceEngine(model_name=model_name, use_k4v4=True)
    res_k4 = k4_eng.generate(prompt, max_new_tokens=64)

    print("\n--- PODSUMOWANIE DEMO ---")
    print(f"FP16 (SDPA)  | Peak VRAM: {res_fp16['peak_vram_mb']} MB | Speed: {res_fp16['tokens_per_sec']} tok/s")
    print(f"Paged-K4V4   | Peak VRAM: {res_k4['peak_vram_mb']} MB | Speed: {res_k4['tokens_per_sec']} tok/s")
    print(f"\nOdpowiedź modelu (Paged-K4V4):\n{res_k4['response']}")

if __name__ == "__main__":
    run_live_demo()
