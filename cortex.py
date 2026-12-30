#!/usr/bin/env python3
import argparse, math, os, random, re, sys, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F

VERSIONS = {
    "4m": (256, 5, 8), "8m": (320, 7, 8), "16m": (384, 9, 6),
    "32m": (512, 11, 8), "64m": (640, 13, 10), "96m": (896, 10, 14), "128m": (768, 18, 12),
}

def model_file(v):
    n = v[:-1]
    tier, ext = ("Lite", "CL") if int(n) <= 16 else ("Ultra", "CU") if int(n) <= 64 else ("Max", "CM")
    return f"Cortex{tier}{n}M.{ext}{n}"

class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).type_as(x) * self.w

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        h = (int(d * 8 / 3) + 7) // 8 * 8
        self.heads, self.n1, self.n2 = heads, RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.w1 = nn.Linear(d, h, bias=False)
        self.w3 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)
    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.reshape(B, T, self.heads, -1).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(B, T, C))
        z = self.n2(x)
        return x + self.w2(F.silu(self.w1(z)) * self.w3(z))

class TinyGPT(nn.Module):
    def __init__(self, d, layers, heads, vocab, ctx):
        super().__init__()
        self.cfg = {"dim": d, "layers": layers, "heads": heads, "vocab": vocab, "context": ctx}
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = RMSNorm(d)
    def forward(self, idx):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        return F.linear(self.norm(x), self.emb.weight)

def get_tok(text_path):
    try:
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    except ImportError:
        sys.exit("Kur: pip install tokenizers")
    tp = Path("data_en/bpe_4096.json")
    if tp.exists():
        return Tokenizer.from_file(str(tp))
    tp.parent.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=4096, min_frequency=2, special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"])
    tok.train([str(text_path)], tr)
    tok.save(str(tp))
    return tok

def load_chat_corpus():
    p = Path("data_en/chat/clean_chat.txt")
    if p.exists() and p.stat().st_size > 2000:
        return p
    try:
        import pyarrow.parquet as pq
        import urllib.request, io
    except ImportError:
        sys.exit("Kur: pip install pyarrow")
    p.parent.mkdir(parents=True, exist_ok=True)
    seed = [("hello", "Hello! How can I help you?"), ("who made you", "I was made by EgeOnderX."), ("what is your name", "My name is CortexLite.")]
    lines = [f"User: {q}\nCortexLite: {a}\n\n" for q, a in seed] * 300
    url = "https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k/resolve/main/data/train_sft-00000-of-00001.parquet"
    raw = urllib.request.urlopen(url, timeout=60).read()
    for msgs in pq.read_table(io.BytesIO(raw), columns=["messages"]).column("messages").to_pylist():
        turns = [t for t in msgs if t.get("role") != "system"]
        for u, v in zip(turns[::2], turns[1::2]):
            a, b = " ".join(str(u.get("content","")).split()), " ".join(str(v.get("content","")).split())
            if a and b and len(a) < 240 and len(b) < 320:
                lines.append(f"User: {a}\nCortexLite: {b}\n\n")
    random.shuffle(lines)
    p.write_text("".join(lines), encoding="utf-8")
    return p

def cmd_train(a):
    corpus = load_chat_corpus()
    tok = get_tok(corpus)
    ids = torch.tensor(tok.encode(corpus.read_text(encoding="utf-8")).ids, dtype=torch.long)
    d, L, h = VERSIONS[a.version]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = TinyGPT(d, L, h, tok.get_vocab_size(), a.context).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.05)
    amp = (dev == "cuda" and torch.cuda.is_bf16_supported())
    out = a.out or model_file(a.version)
    t0 = time.time()
    m.train()
    for step in range(1, a.steps + 1):
        starts = torch.randint(0, len(ids) - a.context - 1, (a.batch,))
        batch_x = torch.stack([ids[s:s+a.context+1] for s in starts]).to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
            logits = m(batch_x[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), batch_x[:, 1:].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == 1:
            dt = (time.time() - t0) / step * (a.steps - step) / 60
            print(f"step {step}/{a.steps} | loss {loss.item():.3f} | kalan ~{dt:.1f} dk", flush=True)
    torch.save({"cfg": m.cfg, "model": m.state_dict()}, out)
    print("Kaydedildi:", out)

def cmd_chat(a):
    tok = get_tok(Path("data_en/chat/clean_chat.txt"))
    ck = torch.load(a.file, map_location="cpu", weights_only=True)
    cfg = ck["cfg"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = TinyGPT(cfg["dim"], cfg["layers"], cfg["heads"], cfg["vocab"], a.context or cfg["context"]).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    while True:
        try:
            s = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not s or s == "/exit":
            break
        prompt = f"User: {s}\nCortexLite:"
        cur = tok.encode(prompt).ids
        for _ in range(80):
            x = torch.tensor([cur[-m.cfg["context"]:]], dtype=torch.long, device=dev)
            with torch.inference_mode():
                logits = m(x)[0, -1].float().clone()
            if cur:
                seen = set(cur[-20:])
                logits = torch.empty_like(logits, dtype=torch.float32).copy_(logits)
                if cur:
                    seen = set(cur[-20:])
                    for t_id in seen:
                        logits[t_id] = logits[t_id] / 1.2 if logits[t_id] > 0 else logits[t_id] * 1.2
            vals, idxs = (logits / 0.85).topk(35)
            nxt = int(idxs[torch.multinomial(vals.softmax(-1), 1)])
            cur.append(nxt)
            txt = tok.decode(cur[len(tok.encode(prompt).ids):])
            if "\nUser:" in txt:
                txt = txt.split("\nUser:")[0]
                print(" " + txt.strip())
                break
        else:
            print(" " + tok.decode(cur[len(tok.encode(prompt).ids):]).strip())

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("version", choices=VERSIONS)
    tr.add_argument("-chat", action="store_true")
    tr.add_argument("--steps", type=int, default=3000)
    tr.add_argument("--batch", type=int, default=16)
    tr.add_argument("--context", type=int, default=256)
    tr.add_argument("--lr", type=float, default=6e-4)
    tr.add_argument("--out")
    ch = sub.add_parser("chat")
    ch.add_argument("file")
    ch.add_argument("--context", type=int)
    a = p.parse_args()
    (cmd_train if a.cmd == "train" else cmd_chat)(a)

if __name__ == "__main__":
    main()
