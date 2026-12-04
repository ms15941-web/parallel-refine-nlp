"""Copy-draft sanity check.

Train the refiner to reproduce the draft (not the reference). If this fails,
the model is not successfully reading/using draft states. If it succeeds, the
main experiment's low copy-rate is a training-objective / inductive-bias issue.

Example (v2 artifacts on a GPU node, from repo `src/`):

  python sanity_copy_draft.py \\
    --drafts drafts_v2.pt --drafterA drafterA2 --drafterB drafterB2 \\
    --ctc --upsample 2 --steps 5000 --eval_every 1000
"""
import argparse, json, math, os, random, time
import torch
import torch.nn.functional as F
import sacrebleu
from model import Seq2Seq, Refiner, drafter_states, PAD, EOS
from data import load_split, pad, token_batches, sp, detok, ROOT

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--name", default="sanity_copy_draft")
p.add_argument("--drafts", default="drafts_v2.pt")
p.add_argument("--drafterA", default="drafterA2")
p.add_argument("--drafterB", default="drafterB2")
p.add_argument("--Ks", default="1,2,4")
p.add_argument("--layers", type=int, default=2)
p.add_argument("--src_layers", type=int, default=2)
p.add_argument("--d", type=int, default=512)
p.add_argument("--ff", type=int, default=1024)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--drop", type=float, default=0.1)
p.add_argument("--ctc", action="store_true")
p.add_argument("--upsample", type=int, default=1)
p.add_argument("--max_rounds", type=int, default=32)
p.add_argument("--steps", type=int, default=5000)
p.add_argument("--max_tokens", type=int, default=8192)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--warmup", type=int, default=500)
p.add_argument("--ls", type=float, default=0.0, help="label smoothing; keep 0 for copy task")
p.add_argument("--eval_every", type=int, default=1000)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--smoke", action="store_true")
p.add_argument("--copy_bleu_pass", type=float, default=70.0,
               help="valid BLEU vs draft at best K to count as PASS")
p.add_argument("--copy_rate_pass", type=float, default=0.30,
               help="exact-match copy rate at best K to count as PASS")
args = p.parse_args()

random.seed(args.seed)
torch.manual_seed(args.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)
out_dir = os.path.join(ROOT, "ckpt", args.name)
os.makedirs(out_dir, exist_ok=True)
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
Ks = [int(k) for k in args.Ks.split(",")]
if max(Ks) > args.max_rounds:
    raise SystemExit(f"--Ks max {max(Ks)} exceeds --max_rounds {args.max_rounds}")


def load_drafter(name):
    path = os.path.join(ROOT, "ckpt", name, "best.pt")
    if not os.path.exists(path):
        raise SystemExit(f"missing drafter checkpoint: {path}")
    ck = torch.load(path, map_location=dev)
    m = Seq2Seq(**ck["cfg"]).to(dev).eval()
    m.load_state_dict(ck["state"])
    for q in m.parameters():
        q.requires_grad_(False)
    return m


draft_path = os.path.join(ROOT, "data", args.drafts)
if not os.path.exists(draft_path):
    raise SystemExit(f"missing drafts file: {draft_path}\n"
                     f"Run prep_data.py, train drafters, then make_drafts.py first.")

print(f"[sanity] device={dev} target=DRAFT (not reference)", flush=True)
drafters = [load_drafter(args.drafterA), load_drafter(args.drafterB)]
tr, va = load_split("train"), load_split("valid")
D = torch.load(draft_path)
V = sp().get_piece_size()
cfg = dict(V=V, d_draft=drafters[0].d, d=args.d, h=args.heads, ff=args.ff, layers=args.layers,
           src_layers=args.src_layers, drop=args.drop, causal=False, no_draft=False,
           ctc=args.ctc, upsample=args.upsample, max_rounds=args.max_rounds)
model = Refiner(**cfg).to(dev)
print(f"[sanity] refiner params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  "
      f"ctc={args.ctc} upsample={args.upsample} Ks={Ks}", flush=True)
opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min((s + 1) / max(args.warmup, 1), math.sqrt(max(args.warmup, 1) / (s + 1))))

groups = {0: [], 1: []}
for i, (toks, g) in D["train"].items():
    if len(toks) > 0:
        groups[g].append(i)
if args.smoke:
    for g in groups:
        groups[g] = groups[g][:150]
lens = {i: max(len(tr["src"][i]), len(D["train"][i][0])) + 8 for g in groups for i in groups[g]}


def make_target(seqs, C):
    t = torch.full((len(seqs), C), PAD, dtype=torch.long)
    trunc = 0
    for j, r in enumerate(seqs):
        r = list(r) + [EOS]
        if len(r) > C:
            trunc += 1
            r = r[:C]
        t[j, :len(r)] = torch.tensor(r)
    return t, trunc


def refine_loss(lo, cmask, targets, ls=0.0, reduction="mean"):
    """targets: list of token-id sequences (drafts), without requiring EOS in the list."""
    if args.ctc:
        # CTC targets must be non-empty; drop EOS if present.
        clean = []
        for r in targets:
            r = [t for t in r if t not in (PAD, EOS)]
            if not r:
                r = [EOS]  # degenerate; keep batch shape valid
            clean.append(r)
        lp = F.log_softmax(lo.float(), -1).transpose(0, 1)
        in_len = model.canvas_mask(cmask).sum(1)
        tl = torch.tensor([len(r) for r in clean], device=dev)
        tg = torch.cat([torch.tensor(r, dtype=torch.long) for r in clean]).to(dev)
        tot = F.ctc_loss(lp, tg, in_len, tl, blank=PAD, reduction="sum", zero_infinity=True)
        n = int(tl.sum())
        bad = int((tl > in_len).sum())
        return (tot / max(n, 1) if reduction == "mean" else tot), n, bad
    tgt, bad = make_target(targets, cmask.size(1))
    tgt = tgt.to(dev)
    n = int(tgt.ne(PAD).sum())
    loss = F.cross_entropy(lo.float().view(-1, V), tgt.view(-1), ignore_index=PAD,
                           label_smoothing=ls, reduction=reduction)
    return loss, n, bad


def step_batch(src_list, draft_list, g):
    src = pad(src_list).to(dev)
    draft = pad(draft_list).to(dev)
    with torch.no_grad(), torch.autocast(**amp):
        mem, m, h, dmask, cmask = drafter_states(drafters[g], src, draft)
    return mem, m, h, dmask, cmask


va_ids = list(range(len(va["src"]))) if not args.smoke else list(range(min(300, len(va["src"]))))
va_draft = D["valid_greedy"]
va_lens = {i: max(len(va["src"][i]), len(va_draft[i])) + 8 for i in va_ids}
s = sp()


def evaluate(decode=False):
    model.eval()
    res = {}
    with torch.no_grad(), torch.autocast(**amp):
        for K in Ks:
            tot, n = 0.0, 0
            hyps, draft_txt, ref_txt, copies = [], [], [], 0
            for b in token_batches(va_ids, va_lens, 8192, shuffle=False):
                drafts_b = [va_draft[i] for i in b]
                mem, m, h, dmask, cmask = step_batch([va["src"][i] for i in b], drafts_b, 0)
                lo = model(mem, m, h, dmask, cmask, K, 0).float()
                l_, n_, _ = refine_loss(lo, cmask, drafts_b, reduction="sum")
                tot += l_.item()
                n += n_
                if decode:
                    out = model.decode(lo, cmask)
                    hyps += out
                    draft_txt += detok(s, drafts_b)
                    ref_txt += [va["ref"][i] for i in b]
                    copies += sum(o == list(d) for o, d in zip(out, drafts_b))
            res[f"nll_K{K}"] = tot / max(n, 1)
            if decode:
                hyp_txt = detok(s, hyps)
                res[f"bleu_vs_draft_K{K}"] = sacrebleu.corpus_bleu(hyp_txt, [draft_txt]).score
                res[f"chrf_vs_draft_K{K}"] = sacrebleu.corpus_chrf(hyp_txt, [draft_txt]).score
                res[f"copy_K{K}"] = copies / max(len(va_ids), 1)
                # vs reference: should stay near the draft's own quality, not climb toward MT
                res[f"bleu_vs_ref_K{K}"] = sacrebleu.corpus_bleu(hyp_txt, [ref_txt]).score
    model.train()
    res["val_nll"] = sum(res[f"nll_K{K}"] for K in Ks) / len(Ks)
    return res


def verdict(res):
    best_k, best_bleu = max(((K, res[f"bleu_vs_draft_K{K}"]) for K in Ks), key=lambda x: x[1])
    copy = res[f"copy_K{best_k}"]
    passed = best_bleu >= args.copy_bleu_pass or copy >= args.copy_rate_pass
    return {
        "pass": passed,
        "best_K": best_k,
        "bleu_vs_draft": best_bleu,
        "chrf_vs_draft": res[f"chrf_vs_draft_K{best_k}"],
        "copy_rate": copy,
        "bleu_vs_ref": res[f"bleu_vs_ref_K{best_k}"],
        "thresholds": {"bleu_vs_draft": args.copy_bleu_pass, "copy_rate": args.copy_rate_pass},
        "interpretation": (
            "PASS: refiner can reproduce the draft from drafter states; "
            "main-experiment failure is likely objective/inductive bias, not a broken draft pathway."
            if passed else
            "FAIL: refiner cannot copy the draft; inspect projection/canvas/CTC/state alignment "
            "before changing the main training objective."
        ),
    }


batches = []
for g in (0, 1):
    for b in token_batches(groups[g], lens, args.max_tokens, shuffle=True, seed=args.seed):
        batches.append((g, b))

step, best, t0, ep = 0, float("inf"), time.time(), 0
log_path = os.path.join(out_dir, "log.jsonl")
log = open(log_path, "a")
model.train()
print(f"[sanity] training {args.steps} steps; loss target = draft tokens", flush=True)
while step < args.steps:
    random.Random(args.seed + ep).shuffle(batches)
    for g, b in batches:
        drafts_b = [D["train"][i][0] for i in b]
        mem, m, h, dmask, cmask = step_batch([tr["src"][i] for i in b], drafts_b, g)
        K = random.choice(Ks)
        with torch.autocast(**amp):
            lo = model(mem, m, h, dmask, cmask, K, g)
        loss, _, _ = refine_loss(lo, cmask, drafts_b, ls=args.ls)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 200 == 0:
            print(f"step {step} K {K} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            do_decode = (step % (args.eval_every * 2) == 0) or step == args.steps
            r = evaluate(decode=do_decode)
            r.update(step=step, time=time.time() - t0)
            print(json.dumps(r), flush=True)
            log.write(json.dumps(r) + "\n")
            log.flush()
            if r["val_nll"] < best:
                best = r["val_nll"]
                torch.save({"cfg": cfg, "state": model.state_dict(), "step": step, "args": vars(args),
                            "task": "copy_draft"}, os.path.join(out_dir, "best.pt"))
        if step >= args.steps:
            break
    ep += 1

# Final decoded evaluation + verdict
final = evaluate(decode=True)
final.update(step=step, time=time.time() - t0)
v = verdict(final)
summary = {"final": final, "verdict": v, "args": vars(args)}
out_json = os.path.join(ROOT, "results", f"{args.name}.json")
with open(out_json, "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps({"verdict": v}, indent=2), flush=True)
print(f"[sanity] wrote {out_json}", flush=True)
print(f"[sanity] {'PASS' if v['pass'] else 'FAIL'}: {v['interpretation']}", flush=True)
