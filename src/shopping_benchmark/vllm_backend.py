"""Fast inference with vLLM: same interface as HFChatModel, but continuous batching + prefix caching.

Many chats are sent at once; vLLM schedules them on the GPU itself, so the GPU is never idle waiting for the
longest answer in a batch. Shared prompt text (system message, instructions, catalog) is computed once and reused.
Pre-quantized checkpoints (AWQ / GPTQ / FP8 / W4A16) are detected automatically (quantization=None).
"""
import time


class VLLMChatModel:
    def __init__(self, model_id, quantization=None, max_model_len=16384, gpu_memory_utilization=0.92,
                 kv_cache_dtype='auto'):
        from vllm import LLM
        from transformers import AutoTokenizer
        from huggingface_hub import model_info
        self.model_id = model_id
        self.llm = LLM(model=model_id, quantization=quantization, dtype='bfloat16',
                       max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                       kv_cache_dtype=kv_cache_dtype, enable_prefix_caching=True, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.commit = model_info(model_id).sha
        self.quantization = quantization or 'from-checkpoint'
        self.model_class = 'vLLM'

    def _render(self, messages):
        try:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=False)
        except Exception:
            if messages and messages[0]['role'] == 'system':
                merged = [{'role': 'user', 'content': messages[0]['content'] + '\n\n' + messages[1]['content']}]
                messages = merged + messages[2:]
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, chats, seed, temperature=0.7, top_p=0.9, max_new_tokens=512):
        """chats: list of message lists. Each chat gets its own seed (seed, seed+1, ...), so results are reproducible."""
        from vllm import SamplingParams
        prompts = [self._render(m) for m in chats]
        params = [SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_new_tokens, seed=seed + i)
                  for i in range(len(prompts))]
        t0 = time.time()
        outs = self.llm.generate(prompts, params, use_tqdm=False)
        replies = [o.outputs[0].text for o in outs]
        return replies, {'seconds': time.time() - t0,
                         'input_tokens': sum(len(o.prompt_token_ids) for o in outs),
                         'output_tokens': sum(len(o.outputs[0].token_ids) for o in outs)}
