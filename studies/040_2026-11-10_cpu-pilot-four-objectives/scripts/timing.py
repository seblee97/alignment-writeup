"""Throughput test: batched sampling, teacher-forced scoring, LoRA training. Uses a randomly initialised model
of the given config when no weights are present (throughput does not depend on the weights)."""
import sys, time, json, os, torch
from transformers import AutoConfig, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
path = sys.argv[1]; budget = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
torch.manual_seed(0)
cfg = AutoConfig.from_pretrained(path)
has_w = os.path.exists(os.path.join(path, 'model.safetensors'))
t = time.time()
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32) if has_w else AutoModelForCausalLM.from_config(cfg).float()
model.eval(); nparam = sum(p.numel() for p in model.parameters())
out = dict(path=os.path.basename(path.rstrip('/')), weights=has_w, params_M=round(nparam / 1e6, 1), load_s=round(time.time() - t, 1), threads=torch.get_num_threads())
V = cfg.vocab_size
def timed(fn, min_reps=1):
    n = 0; t0 = time.time()
    while True:
        fn(); n += 1
        if n >= min_reps and time.time() - t0 > budget / 3: break
    return (time.time() - t0) / n
# 1. generation: 32 prompts x 40 tokens, 32 new tokens each
B, P, N = 32, 40, 32
ids = torch.randint(5, V - 5, (B, P))
def gen():
    with torch.no_grad(): model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=True, max_new_tokens=N, min_new_tokens=N, pad_token_id=0)
out['gen_tok_s'] = round(B * N / timed(gen), 1)
# 2. scoring: 32 sequences x 80 tokens
ids2 = torch.randint(5, V - 5, (32, 80))
def score():
    with torch.no_grad(): model(ids2, labels=ids2)
out['score_tok_s'] = round(32 * 80 / timed(score), 1)
# 3. LoRA training: batch 16 x 80 tokens, rank 16 on all linear projections
names = sorted({n.split('.')[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and 'lm_head' not in n})
pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=names, task_type='CAUSAL_LM')); pm.train()
opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-4)
ids3 = torch.randint(5, V - 5, (16, 80))
def step():
    loss = pm(ids3, labels=ids3).loss; loss.backward(); opt.step(); opt.zero_grad()
out['train_tok_s'] = round(16 * 80 / timed(step), 1); out['lora_params_M'] = round(sum(p.numel() for p in pm.parameters() if p.requires_grad) / 1e6, 2)
print(json.dumps(out))
