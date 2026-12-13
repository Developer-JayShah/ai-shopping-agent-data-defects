"""STEP 5: QLoRA fine-tuning of Qwen on the evidence-aware training examples (runs in its own process).

The base model is loaded in 4-bit (NF4) and frozen; only small LoRA matrices (rank 16) on the attention and MLP
layers of the language model are trained. Loss is computed ONLY on the answer tokens, so the model learns how to
answer, not to repeat the prompt. Checkpoints are saved to Drive, so a disconnect can be resumed.

Usage: python -u scripts/finetune_qwen.py
"""
import argparse, datetime, hashlib, json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

LORA_TARGETS = r'^(?!.*(visual|vision|audio)).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$'


def now():
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def log(*a):
    print(now(), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='Qwen/Qwen3.8-27B')
    ap.add_argument('--data', default='data/finetune')
    ap.add_argument('--out', default='models/qwen_evidence_lora')
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--alpha', type=int, default=32)
    ap.add_argument('--grad-accum', type=int, default=8)
    ap.add_argument('--max-len', type=int, default=6144)
    ap.add_argument('--eval-subset', type=int, default=48)
    ap.add_argument('--seed', type=int, default=20261203)
    a = ap.parse_args()

    import torch
    import transformers
    from transformers import (AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, TrainerCallback)
    from peft import LoraConfig, get_peft_model
    from huggingface_hub import model_info

    t_start = time.time()
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def render_prompt(messages):          # IDENTICAL to the experiment's VLLMChatModel._render
        try:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception:
            if messages and messages[0]['role'] == 'system':
                messages = [{'role': 'user', 'content': messages[0]['content'] + '\n\n' + messages[1]['content']}] + messages[2:]
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def render_full(messages):
        try:
            return tok.apply_chat_template(messages, tokenize=False, enable_thinking=False)
        except Exception:
            return None

    def encode(example):
        msgs = example['messages']
        prompt = render_prompt(msgs[:2])
        full = render_full(msgs)
        if full is not None and full.startswith(prompt):
            completion = full[len(prompt):].rstrip('\n')    # answer + the template's own end-of-turn token
        else:
            completion = msgs[2]['content'] + tok.eos_token
        p_ids = tok(prompt, add_special_tokens=False)['input_ids']
        c_ids = tok(completion, add_special_tokens=False)['input_ids']
        return {'input_ids': p_ids + c_ids, 'labels': [-100] * len(p_ids) + c_ids}

    def load(name):
        return [json.loads(l) for l in open(os.path.join(a.data, name))]

    train_raw, val_raw = load('train.jsonl'), load('val.jsonl')
    train = [encode(e) for e in train_raw]
    val = [encode(e) for e in val_raw]
    too_long = sum(len(e['input_ids']) > a.max_len for e in train + val)
    train = [e for e in train if len(e['input_ids']) <= a.max_len]
    val = [e for e in val if len(e['input_ids']) <= a.max_len]
    lengths = [len(e['input_ids']) for e in train]
    log(f'examples: train {len(train)} | val {len(val)} | dropped (too long) {too_long} | '
        f'tokens per example: median {sorted(lengths)[len(lengths) // 2]}, max {max(lengths)} | '
        f'answer tokens trained: {sum(sum(l != -100 for l in e["labels"]) for e in train):,}')
    import random
    val_eval = random.Random(a.seed).sample(val, min(a.eval_subset, len(val)))

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16)
    model, errors = None, []
    for cls_name in ('AutoModelForCausalLM', 'AutoModelForImageTextToText'):
        try:
            model = getattr(transformers, cls_name).from_pretrained(
                a.base, quantization_config=quant, torch_dtype=torch.bfloat16, device_map={'': 0},
                attn_implementation='sdpa')
            log('loaded base', a.base, 'with', cls_name)
            break
        except Exception as e:
            errors.append(f'{cls_name}: {str(e)[:300]}')
    if model is None:
        log('could not load base model:\n' + '\n'.join(errors))
        sys.exit(1)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()

    lora = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM',
                      target_modules=LORA_TARGETS)
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f'trainable LoRA parameters: {trainable:,} of {total:,} ({100 * trainable / total:.3f}%)')
    assert trainable > 0, 'No LoRA layers matched: check the module names.'

    class ListDataset(torch.utils.data.Dataset):
        def __init__(self, rows): self.rows = rows
        def __len__(self): return len(self.rows)
        def __getitem__(self, i): return self.rows[i]

    def collate(batch):
        n = max(len(b['input_ids']) for b in batch)
        ids = torch.full((len(batch), n), tok.pad_token_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            ids[i, :len(b['input_ids'])] = torch.tensor(b['input_ids'])
            lab[i, :len(b['labels'])] = torch.tensor(b['labels'])
            att[i, :len(b['input_ids'])] = 1
        return {'input_ids': ids, 'labels': lab, 'attention_mask': att}

    class PrintLog(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            if logs:
                keep = {k: round(v, 4) if isinstance(v, float) else v for k, v in logs.items()
                        if k in ('loss', 'eval_loss', 'learning_rate', 'grad_norm', 'epoch')}
                log(f'step {state.global_step}/{state.max_steps}', keep)

    ckpt_dir = a.out + '_checkpoints'
    import inspect, math
    steps_planned = math.ceil(len(train) * a.epochs / a.grad_accum)
    wanted = dict(
        output_dir=ckpt_dir, num_train_epochs=a.epochs, per_device_train_batch_size=1,
        per_device_eval_batch_size=1, gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr,
        lr_scheduler_type='cosine', warmup_steps=max(1, round(0.05 * steps_planned)),   # = 5% warm-up
        weight_decay=0.0, bf16=True, optim='paged_adamw_8bit',
        logging_steps=5, eval_strategy='steps', eval_steps=25, save_strategy='steps', save_steps=25,
        save_total_limit=2, report_to='none', seed=a.seed, data_seed=a.seed, remove_unused_columns=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        disable_tqdm=True)
    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    skipped = sorted(k for k in wanted if k not in accepted)
    if skipped:
        log('this transformers version does not accept (skipped):', skipped)
    args = TrainingArguments(**{k: v for k, v in wanted.items() if k in accepted})
    trainer = Trainer(model=model, args=args, train_dataset=ListDataset(train), eval_dataset=ListDataset(val_eval),
                      data_collator=collate, callbacks=[PrintLog()])

    resume = os.path.isdir(ckpt_dir) and any(d.startswith('checkpoint-') for d in os.listdir(ckpt_dir))
    log('resuming from the last checkpoint' if resume else 'starting training', f'| steps planned: '
        f'{int(len(train) * a.epochs / a.grad_accum)}')
    trainer.train(resume_from_checkpoint=True if resume else None)

    final_eval = trainer.evaluate(eval_dataset=ListDataset(val))
    log('final validation loss (all validation examples):', round(final_eval['eval_loss'], 4))

    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    os.makedirs('results/finetune', exist_ok=True)
    json.dump(trainer.state.log_history, open('results/finetune/training_log_history.json', 'w'), indent=1)

    sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]
    adapter_file = next(os.path.join(a.out, f) for f in os.listdir(a.out) if f.startswith('adapter_model'))
    manifest = {
        'step': 'step5_finetune', 'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'base_model': a.base, 'base_commit': model_info(a.base).sha, 'method': 'QLoRA (NF4 4-bit base, bf16 LoRA)',
        'lora': {'rank': a.rank, 'alpha': a.alpha, 'dropout': 0.05, 'target_modules': LORA_TARGETS},
        'training': {'epochs': a.epochs, 'learning_rate': a.lr, 'batch_size': 1, 'grad_accum': a.grad_accum,
                     'effective_batch': a.grad_accum, 'scheduler': 'cosine', 'warmup_ratio': 0.05,
                     'optimizer': 'paged_adamw_8bit', 'max_len': a.max_len, 'seed': a.seed},
        'data': {'train_examples': len(train), 'val_examples': len(val), 'dropped_too_long': too_long,
                 'train_sha256': sha(os.path.join(a.data, 'train.jsonl')),
                 'val_sha256': sha(os.path.join(a.data, 'val.jsonl'))},
        'trainable_parameters': trainable, 'total_parameters': total,
        'final_train_loss': next((h['loss'] for h in reversed(trainer.state.log_history) if 'loss' in h), None),
        'final_val_loss': final_eval['eval_loss'],
        'adapter_sha256': sha(adapter_file), 'minutes': round((time.time() - t_start) / 60, 1),
        'versions': {'torch': torch.__version__, 'transformers': transformers.__version__,
                     'peft': __import__('peft').__version__},
    }
    json.dump(manifest, open('results/finetune/finetune_manifest.json', 'w'), indent=2)
    log('saved adapter to', a.out, '| FINISHED training in', manifest['minutes'], 'min')


if __name__ == '__main__':
    main()
