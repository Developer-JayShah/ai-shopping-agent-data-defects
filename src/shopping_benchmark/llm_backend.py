"""Load a Hugging Face model in 4-bit and generate replies for a BATCH of chats."""
import time


class HFChatModel:
    def __init__(self, model_id, load_in_4bit=True):
        import torch
        from transformers import AutoTokenizer, BitsAndBytesConfig
        self.torch, self.model_id = torch, model_id
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                   bnb_4bit_compute_dtype=torch.bfloat16) if load_in_4bit else None
        self.model = None
        errors = []
        for cls_name in ('AutoModelForCausalLM', 'AutoModelForImageTextToText'):
            try:
                import transformers
                cls = getattr(transformers, cls_name)
                self.model = cls.from_pretrained(model_id, device_map='auto', quantization_config=quant,
                                                 torch_dtype=torch.bfloat16)
                self.model_class = cls_name
                break
            except Exception as e:        # some new models only load with the multimodal class
                errors.append(f'{cls_name}: {e}')
        if self.model is None:
            raise RuntimeError('Could not load model:\n' + '\n'.join(errors))
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.tokenizer.padding_side = 'left'
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.commit = getattr(self.model.config, '_commit_hash', None)
        self.quantization = '4bit-nf4' if load_in_4bit else 'bf16'

    def _render(self, messages):
        try:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=False)
        except Exception:
            # some chat templates have no 'system' role: fold it into the first user message
            if messages and messages[0]['role'] == 'system':
                merged = [{'role': 'user', 'content': messages[0]['content'] + '\n\n' + messages[1]['content']}]
                messages = merged + messages[2:]
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, chats, seed, temperature=0.7, top_p=0.9, max_new_tokens=512):
        """chats: list of message lists. One seed per batch (batches are formed deterministically)."""
        torch = self.torch
        texts = [self._render(m) for m in chats]
        enc = self.tokenizer(texts, return_tensors='pt', padding=True, add_special_tokens=False).to(self.model.device)
        torch.manual_seed(seed)
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(**enc, do_sample=True, temperature=temperature, top_p=top_p,
                                      max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.pad_token_id)
        new = out[:, enc['input_ids'].shape[1]:]
        replies = self.tokenizer.batch_decode(new, skip_special_tokens=True)
        return replies, {'seconds': time.time() - t0, 'input_tokens': int(enc['input_ids'].shape[1]),
                         'output_tokens': int((new != self.tokenizer.pad_token_id).sum())}
