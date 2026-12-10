import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import k4v4_attention.hf_attention
from k4v4_attention.hf_cache import K4V4DynamicCache

SUPPORTED_ARCHITECTURES = ("llama", "qwen2", "qwen3", "mistral")

class K4V4InferenceEngine:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct", use_k4v4: bool = True):
        self.model_name = model_name
        self.use_k4v4 = use_k4v4
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        attn_impl = "paged_k4v4" if (use_k4v4 and self.device == "cuda") else "sdpa"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map=self.device,
            attn_implementation=attn_impl,
        )
        self.model.eval()
        arch = getattr(self.model.config, "model_type", "unknown")
        print(f"[ENGINE] Załadowano {model_name} (arch={arch}, backend={attn_impl}, device={self.device})")

    def generate(self, prompt: str, max_new_tokens: int = 128) -> dict:
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        in_tokens = inputs["input_ids"].shape[1]

        t0 = time.perf_counter()
        with torch.no_grad():
            gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
            if self.use_k4v4 and self.device == "cuda":
                gen_kwargs["past_key_values"] = K4V4DynamicCache()
            out = self.model.generate(**inputs, **gen_kwargs)
        elapsed = max(1e-6, time.perf_counter() - t0)

        out_tokens = out.shape[1] - in_tokens
        text = self.tokenizer.decode(out[0][in_tokens:], skip_special_tokens=True).strip()
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if self.device == "cuda" else 0.0

        return {
            "model": self.model_name,
            "backend": "paged_k4v4" if self.use_k4v4 else "fp16_sdpa",
            "response": text,
            "prompt_tokens": in_tokens,
            "generated_tokens": out_tokens,
            "tokens_per_sec": round(out_tokens / elapsed, 1),
            "peak_vram_mb": peak_vram_mb,
        }

def run_inference_server(model_name: str, port: int = 8000):
    engine = K4V4InferenceEngine(model_name=model_name, use_k4v4=True)

    class APIHandler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"status": "ok", "model": model_name, "supported": SUPPORTED_ARCHITECTURES}).encode())

        def do_POST(self):
            if self.path in ("/generate", "/v1/chat/completions"):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                prompt = body.get("prompt") or body.get("messages", [{}])[-1].get("content", "")
                max_tok = int(body.get("max_new_tokens", 128))
                res = engine.generate(prompt, max_new_tokens=max_tok)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(res).encode("utf-8"))

    print(f"[API] Paged-K4V4 Inference Server nasłuchuje na http://0.0.0:{port}")
    HTTPServer(("0.0.0.0", port), APIHandler).serve_forever()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="Llama, Qwen lub Mistral model ID")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    run_inference_server(args.model, args.port)
