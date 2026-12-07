import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from k4v4_attention import K4V4DynamicCache, register_paged_k4v4

def main():
    register_paged_k4v4()
    model_id = "Qwen/Qwen2.5-3B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="cuda",
        attn_implementation="paged_k4v4",
    )

    messages = [{"role": "user", "content": "Explain why 4-bit KV cache quantization with Hadamard rotation saves GPU memory."}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to("cuda")

    cache = K4V4DynamicCache(max_blocks_per_layer=256, block_size=64, use_hadamard=True, sink_tokens=4)
    cur_ids = inputs["input_ids"]
    seq_len = cur_ids.shape[1]
    generated = []

    with torch.no_grad():
        out = model(input_ids=cur_ids, past_key_values=cache, cache_position=torch.arange(seq_len, device="cuda"), use_cache=True)
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_token.item())

        for step in range(200):
            out = model(input_ids=next_token, past_key_values=cache, cache_position=torch.tensor([seq_len + step], device="cuda"), use_cache=True)
            next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            if next_token.item() == tokenizer.eos_token_id:
                break
            generated.append(next_token.item())

    print(tokenizer.decode(generated, skip_special_tokens=True))
    st = cache.layers_state[0]
    print(f"\n[Stats] Sink FP16: {st['sink_len']} | Quantized 4-bit: {st['quantized_tokens']} | Residual FP16: {st['res_len']}")

if __name__ == "__main__":
    main()
