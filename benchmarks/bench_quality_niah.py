import functools, random, uuid, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from transformers.cache_utils import DynamicCache
from k4v4_attention import PagedK4V4LayerCache, paged_k4v4_forward
from k4v4_attention.sparse_kernel import select_top_pages_fused

def build_multi_key_niah(num_needles=4, filler_repeats=130):
    needles = {f'ALPHA-{random.randint(1000, 9999)}': str(uuid.uuid4())[:8].upper() for _ in range(num_needles)}
    filler = 'The architectural design of distributed memory systems relies on predictable cache line alignment, asynchronous DMA transfers, and minimizing host-device synchronization barriers across streaming multiprocessors. '
    chunks = [filler for _ in range(filler_repeats)]
    for pos, (k, v) in zip([int(filler_repeats * p) for p in (0.15, 0.40, 0.65, 0.85)], needles.items()):
        chunks.insert(pos, f'\n[CONFIDENTIAL RECORD: The secret passkey for {k} is {v}.]\n')
    keys_str = ', '.join(needles.keys())
    prompt = f'<|im_start|>system\nYou are a precise assistant. Extract exact passkeys from the text.<|im_end|>\n<|im_start|>user\nRead the following technical log carefully:\n\n{"".join(chunks)}\n\nList the exact secret passkeys for these keys: {keys_str}. Format: KEY: PASSKEY.<|im_end|>\n<|im_start|>assistant\n'
    return prompt, needles
