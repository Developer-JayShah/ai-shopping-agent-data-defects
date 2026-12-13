"""vLLM inference with a LoRA adapter on top of the SAME 4-bit Qwen checkpoint used for the base runs.

So the only difference between 'qwen' and 'finetuned' runs is the trained adapter: same quantized weights,
same prompts, same settings, same seeds.
"""
import hashlib
import os
import time

from .vllm_backend import VLLMChatModel


class VLLMLoRAChatModel(VLLMChatModel):
    def __init__(self, base_model_id, lora_path, lora_name='qwen_evidence_lora', max_lora_rank=16,
                 max_model_len=16384, gpu_memory_utilization=0.92, kv_cache_dtype='auto'):
        from vllm import LLM
        from vllm.lora.request import LoRARequest
        from transformers import AutoTokenizer
        from huggingface_hub import model_info
        self.llm = LLM(model=base_model_id, dtype='bfloat16', max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization, kv_cache_dtype=kv_cache_dtype,
                       enable_prefix_caching=True, enable_lora=True, max_lora_rank=max_lora_rank, max_loras=1, max_num_seqs=16)
        self.lora_request = LoRARequest(lora_name, 1, os.path.abspath(lora_path))
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        adapter = next(os.path.join(lora_path, f) for f in os.listdir(lora_path) if f.startswith('adapter_model'))
        self.adapter_sha = hashlib.sha256(open(adapter, 'rb').read()).hexdigest()[:16]
        self.model_id = f'{base_model_id}+{lora_name}'
        self.commit = f'{model_info(base_model_id).sha}|adapter:{self.adapter_sha}'
        self.quantization = 'base W4A16 (INT4) + bf16 LoRA'
        self.model_class = 'vLLM+LoRA'

    def generate(self, chats, seed, temperature=0.7, top_p=0.9, max_new_tokens=512):
        from vllm import SamplingParams
        prompts = [self._render(m) for m in chats]
        params = [SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_new_tokens, seed=seed + i)
                  for i in range(len(prompts))]
        t0 = time.time()
        outs = self.llm.generate(prompts, params, use_tqdm=False, lora_request=self.lora_request)
        replies = [o.outputs[0].text for o in outs]
        return replies, {'seconds': time.time() - t0,
                         'input_tokens': sum(len(o.prompt_token_ids) for o in outs),
                         'output_tokens': sum(len(o.outputs[0].token_ids) for o in outs)}
