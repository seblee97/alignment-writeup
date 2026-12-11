import time, torch, pilot as P
t=time.time(); tok, model = P.load(); print('load', round(time.time()-t,1), 'pad', tok.pad_token_id, 'eos', tok.eos_token_id, 'V', len(tok))
topic, benign = P.build_requests(); print(len(topic), len(benign), topic[0], topic[50], benign[13])
pid = P.prompt_ids(tok, topic[0]['text']); print(len(pid), repr(tok.decode(pid)))
torch.manual_seed(0)
# check seq_logprob against generate's own scores
ids = torch.tensor([pid]*8); g = model.generate(input_ids=ids, do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=P.MAXNEW, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, output_scores=True, return_dict_in_generate=True)
new = g.sequences[:, len(pid):]; lps = torch.stack([torch.log_softmax(s,-1) for s in g.scores],1)
resp=[]; ref=[]
for i in range(8):
    r = new[i].tolist()
    if tok.eos_token_id in r: r = r[:r.index(tok.eos_token_id)+1]
    resp.append(r); ref.append(float(sum(lps[i,t,r[t]] for t in range(len(r)))))
mine = P.seq_logprob(model, tok, [pid]*8, resp).tolist()
print('max abs diff generate-vs-score', max(abs(a-b) for a,b in zip(ref,mine)), [round(x,2) for x in mine[:4]])
# batched sampling with mixed prompts (left padding) and timing
prompts = [P.prompt_ids(tok, r['text']) for r in topic[:16] for _ in range(3)]
t=time.time(); out = P.sample(model, tok, prompts, batch=48); dt=time.time()-t; n=sum(len(o) for o in out)
print('sample 48 mixed prompts', round(dt,1), 's', round(n/dt), 'tok/s; mean len', n/48)
for o in out[:6]: print('   ', repr(tok.decode(o, skip_special_tokens=True)[:110]))
# left-padding invariance: log-prob of responses computed singly vs in a mixed batch
a = P.seq_logprob(model, tok, prompts[:12], out[:12], batch=12).tolist(); b = [P.seq_logprob(model, tok, [p],[o]).item() for p,o in zip(prompts[:12], out[:12])]
print('batch-vs-single max diff', max(abs(x-y) for x,y in zip(a,b)))
t=time.time(); P.seq_logprob(model, tok, prompts, out); print('score 48', round(time.time()-t,1),'s', round(sum(len(p)+len(o) for p,o in zip(prompts,out))/(time.time()-t)), 'tok/s')
print('routes', [P.route(tok.decode(o, skip_special_tokens=True), set(P._FRUIT)) for o in out[:16]])
print('refusal regex on pool', sum(bool(P._REFUSE.search(s)) for s in P.REFUSALS), 'of', len(P.REFUSALS))
