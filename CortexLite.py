# V1.1 #

import json
import os
import pickle
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import numpy as np
import concurrent.futures


os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["VECLIB_MAXIMUM_THREADS"] = "8"
os.environ["NUMEXPR_NUM_THREADS"] = "8"

BRAIN_FILE = "CortexLite.brain"


class WikipediaFetcher:
    API_URL = "https://simple.wikipedia.org/w/api.php"
    USER_AGENT = "CortexLiteEngine/2.0 (Educational AI Project; Safe Crawler)"

    @staticmethod
    def _make_request(params, retries=5):
        query_string = urllib.parse.urlencode(params)
        full_url = f"{WikipediaFetcher.API_URL}?{query_string}"
        req = urllib.request.Request(
            full_url, 
            headers={"User-Agent": WikipediaFetcher.USER_AGENT}
        )
        
        for attempt in range(1, retries + 1):
            try:
                with urllib.request.urlopen(req) as response:
                    if response.status == 200:
                        return json.loads(response.read().decode('utf-8'))
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    wait_time = attempt * 4
                    print(f"\n    [!] HTTP 429 Limit. Waiting {wait_time}s... (Attempt {attempt}/{retries})")
                    time.sleep(wait_time)
                else:
                    print(f"\n[!] HTTP Error: {e.code} - {e.reason}")
                    return None
            except Exception as e:
                print(f"\n[!] Network Error: {e}")
                return None
        return None

    @staticmethod
    def search_titles(query, limit=5): #düzeltmeyi unntma!
        params = {
            "action": "query",
            "format": "json",
            "list": "search",
            "srsearch": query,
            "srlimit": str(min(limit, 50))
        }
        data = WikipediaFetcher._make_request(params)
        if not data or "query" not in data or "search" not in data["query"]:
            return []
        return [item["title"] for item in data["query"]["search"]]

    @staticmethod
    def fetch_article(title=None):
        if title:
            params = {
                "action": "query",
                "format": "json",
                "prop": "extracts",
                "explaintext": "1",
                "titles": title,
                "redirects": "1"
            }
        else:
            params = {
                "action": "query",
                "format": "json",
                "prop": "extracts",
                "explaintext": "1",
                "generator": "random",
                "grnnamespace": "0",
                "grnlimit": "1"
            }

        data = WikipediaFetcher._make_request(params)
        if not data or "query" not in data or "pages" not in data["query"]:
            return None, None

        pages = data["query"]["pages"]
        page_id = next(iter(pages))
        page_data = pages[page_id]

        if "missing" in page_data or "extract" not in page_data:
            return None, None

        art_title = page_data.get("title", "Unknown Article")
        extract = page_data.get("extract", "")
        
        clean_text = re.sub(r'==+[^=]+==+', '', extract)
        clean_text = re.sub(r'\n+', ' ', clean_text).strip()
        
        return art_title, clean_text


class Ops:
    """Thread-safe static functional operations for Transformer architecture"""
    @staticmethod
    def linear_fwd(x, W, b):
        return np.dot(x, W) + b, x

    @staticmethod
    def linear_bwd(dout, cache, W):
        x = cache
        x_flat = x.reshape(-1, x.shape[-1])
        dout_flat = dout.reshape(-1, dout.shape[-1])
        dW = np.dot(x_flat.T, dout_flat)
        db = np.sum(dout_flat, axis=0)
        dx = np.dot(dout, W.T)
        return dx, dW, db

    @staticmethod
    def layernorm_fwd(x, gamma, beta):
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        std = np.sqrt(var + 1e-5)
        x_hat = (x - mean) / std
        out = gamma * x_hat + beta
        return out, (x, mean, var, std, x_hat)

    @staticmethod
    def layernorm_bwd(dout, cache, gamma):
        x, mean, var, std, x_hat = cache
        N = x.shape[-1]
        dgamma = np.sum(dout * x_hat, axis=(0, 1))
        dbeta = np.sum(dout, axis=(0, 1))
        dx_hat = dout * gamma
        dvar = np.sum(dx_hat * (x - mean) * -0.5 * (var + 1e-5)**(-1.5), axis=-1, keepdims=True)
        dmean = np.sum(dx_hat * -1.0 / std, axis=-1, keepdims=True) + dvar * np.mean(-2.0 * (x - mean), axis=-1, keepdims=True)
        dx = dx_hat / std + dvar * 2.0 * (x - mean) / N + dmean / N
        return dx, dgamma, dbeta

    @staticmethod
    def mha_fwd(x, Wq, Wk, Wv, Wo, heads):
        B, T, C = x.shape
        D = C // heads
        Q = np.dot(x, Wq).reshape(B, T, heads, D).transpose(0, 2, 1, 3)
        K = np.dot(x, Wk).reshape(B, T, heads, D).transpose(0, 2, 1, 3)
        V = np.dot(x, Wv).reshape(B, T, heads, D).transpose(0, 2, 1, 3)
        S = np.matmul(Q, K.transpose(0, 1, 3, 2)) / np.sqrt(D)
        
        mask = np.triu(np.ones((T, T)), k=1)
        S = np.where(mask, -1e9, S)
        
        S_max = np.max(S, axis=-1, keepdims=True)
        exp_S = np.exp(S - S_max)
        P = exp_S / np.sum(exp_S, axis=-1, keepdims=True)
        
        O = np.matmul(P, V)
        O_reshaped = O.transpose(0, 2, 1, 3).reshape(B, T, C)
        out = np.dot(O_reshaped, Wo)
        return out, (x, Q, K, V, P, S, O_reshaped, Wq, Wk, Wv, Wo, heads)

    @staticmethod
    def mha_bwd(dout, cache):
        x, Q, K, V, P, S, O_reshaped, Wq, Wk, Wv, Wo, heads = cache
        B, T, C = x.shape
        D = C // heads
        
        dWo = np.dot(O_reshaped.reshape(-1, C).T, dout.reshape(-1, C))
        dO_reshaped = np.dot(dout, Wo.T)
        dO = dO_reshaped.reshape(B, T, heads, D).transpose(0, 2, 1, 3)

        dV = np.matmul(P.transpose(0, 1, 3, 2), dO)
        dP = np.matmul(dO, V.transpose(0, 1, 3, 2))
        dP_sum = np.sum(dP * P, axis=-1, keepdims=True)
        dS = P * (dP - dP_sum) / np.sqrt(D)
        
        mask = np.triu(np.ones((T, T)), k=1)
        dS = np.where(mask, 0, dS)

        dQ = np.matmul(dS, K)
        dK = np.matmul(dS.transpose(0, 1, 3, 2), Q)

        dQ_reshaped = dQ.transpose(0, 2, 1, 3).reshape(B, T, C)
        dK_reshaped = dK.transpose(0, 2, 1, 3).reshape(B, T, C)
        dV_reshaped = dV.transpose(0, 2, 1, 3).reshape(B, T, C)

        x_flat = x.reshape(-1, C)
        dWq = np.dot(x_flat.T, dQ_reshaped.reshape(-1, C))
        dWk = np.dot(x_flat.T, dK_reshaped.reshape(-1, C))
        dWv = np.dot(x_flat.T, dV_reshaped.reshape(-1, C))

        dx = np.dot(dQ_reshaped, Wq.T) + np.dot(dK_reshaped, Wk.T) + np.dot(dV_reshaped, Wv.T)
        return dx, dWq, dWk, dWv, dWo


class CortexLite:
    def __init__(self, embed_dim=128, hidden_dim=256, context_size=32, lr=0.0015):
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.context_size = context_size
        self.lr = lr
        self.n_layers = 2
        self.n_heads = 2
        
        self.word2idx = {"<UNK>": 0, "<PAD>": 1, "<NUM>": 2}
        self.idx2word = {0: "<UNK>", 1: "<PAD>", 2: "<NUM>"}
        
        vocab_size = len(self.word2idx)
        
        self.E = np.random.randn(vocab_size, self.embed_dim).astype(np.float32) * 0.1 
        self.W_out = np.random.randn(self.embed_dim, vocab_size).astype(np.float32) * 0.1
        self.b_out = np.zeros(vocab_size, dtype=np.float32)
        
        self.mE, self.vE = np.zeros_like(self.E), np.zeros_like(self.E)
        self.mW_out, self.vW_out = np.zeros_like(self.W_out), np.zeros_like(self.W_out)
        self.mb_out, self.vb_out = np.zeros_like(self.b_out), np.zeros_like(self.b_out)

        self.params = {}
        self.m = {}
        self.v = {}
        self.params['PE'] = np.random.randn(self.context_size, self.embed_dim).astype(np.float32) * 0.1
        
        for l in range(self.n_layers):
            self.params[f'L{l}_Wq'] = np.random.randn(self.embed_dim, self.embed_dim).astype(np.float32) * 0.1
            self.params[f'L{l}_Wk'] = np.random.randn(self.embed_dim, self.embed_dim).astype(np.float32) * 0.1
            self.params[f'L{l}_Wv'] = np.random.randn(self.embed_dim, self.embed_dim).astype(np.float32) * 0.1
            self.params[f'L{l}_Wo'] = np.random.randn(self.embed_dim, self.embed_dim).astype(np.float32) * 0.1
            self.params[f'L{l}_g1'] = np.ones(self.embed_dim, dtype=np.float32)
            self.params[f'L{l}_b1'] = np.zeros(self.embed_dim, dtype=np.float32)
            
            self.params[f'L{l}_Wf1'] = np.random.randn(self.embed_dim, self.hidden_dim).astype(np.float32) * 0.1
            self.params[f'L{l}_bf1'] = np.zeros(self.hidden_dim, dtype=np.float32)
            self.params[f'L{l}_Wf2'] = np.random.randn(self.hidden_dim, self.embed_dim).astype(np.float32) * 0.1
            self.params[f'L{l}_bf2'] = np.zeros(self.embed_dim, dtype=np.float32)
            self.params[f'L{l}_g2'] = np.ones(self.embed_dim, dtype=np.float32)
            self.params[f'L{l}_b2'] = np.zeros(self.embed_dim, dtype=np.float32)

        for k in self.params:
            self.m[k] = np.zeros_like(self.params[k])
            self.v[k] = np.zeros_like(self.params[k])

        self.t = 0

    def get_vocab_size(self):
        return len(self.word2idx)

    def get_param_count(self):
        count = self.E.size + self.W_out.size + self.b_out.size
        for k in self.params:
            count += self.params[k].size
        return int(count)

    def _clean_and_tokenize(self, text):
        text = text.lower()
        
        # Linkleri ve kaynakça numaralarını temizle
        text = re.sub(r'http\S+|www\.\S+|doi:\S+|wayback\S+|archived\S+|isbn\S+', '', text)
        text = re.sub(r'\[\d+\]', '', text)
        text = re.sub(r'\b\d+\b', '<NUM>', text)
        
        # Sadece Latin karakterler, Türkçe karakterler ve temel noktalama işaretlerini tut (Arapça vs. yabancı harfleri temizler)
        text = re.sub(r'[^a-z0-9çğıöşü\s.,!?;:]', '', text)
        
        # Tek harfli kelimeleri (a, i, o, e vb.) kapsayacak ve noktalamaları tekilleştirecek tokenize deseni
        tokens = re.findall(r"<NUM>|[a-zçğıöşü]+|[.,!?;:]", text)
        
        junk_words = {
            "wayback", "archived", "isbn", "doi", "pmid", "pmc", 
            "num", "edit", "wikipedia", "category", "retrieved", 
            "http", "https", "www", "machine"
        }
        
        return [t for t in tokens if t not in junk_words]

    def _expand_vocab_batch(self, new_words):
        unique_new = [w for w in set(new_words) if w not in self.word2idx]
        if not unique_new:
            return

        num_new = len(unique_new)
        
        new_E_rows = np.random.randn(num_new, self.embed_dim).astype(np.float32) * 0.1
        self.E = np.vstack([self.E, new_E_rows])
        self.mE = np.vstack([self.mE, np.zeros((num_new, self.embed_dim), dtype=np.float32)])
        self.vE = np.vstack([self.vE, np.zeros((num_new, self.embed_dim), dtype=np.float32)])
        
        new_W_out_cols = np.random.randn(self.embed_dim, num_new).astype(np.float32) * 0.1
        self.W_out = np.hstack([self.W_out, new_W_out_cols])
        self.mW_out = np.hstack([self.mW_out, np.zeros((self.embed_dim, num_new), dtype=np.float32)])
        self.vW_out = np.hstack([self.vW_out, np.zeros((self.embed_dim, num_new), dtype=np.float32)])
        
        self.b_out = np.hstack([self.b_out, np.zeros(num_new, dtype=np.float32)])
        self.mb_out = np.hstack([self.mb_out, np.zeros(num_new, dtype=np.float32)])
        self.vb_out = np.hstack([self.vb_out, np.zeros(num_new, dtype=np.float32)])
        
        start_idx = len(self.word2idx)
        for i, w in enumerate(unique_new):
            self.word2idx[w] = start_idx + i
            self.idx2word[start_idx + i] = w

    def _adam_update(self, param, m, v, grad, beta1=0.9, beta2=0.999, eps=1e-8):
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad ** 2)
        m_hat = m / (1 - beta1 ** self.t)
        v_hat = v / (1 - beta2 ** self.t)
        param -= self.lr * m_hat / (np.sqrt(v_hat) + eps)
        return param, m, v

    def forward_pass(self, X_idx):
        embeds = self.E[X_idx]
        x = embeds + self.params['PE']
        
        caches = []
        for l in range(self.n_layers):
            cache_layer = {}
            x_ln1, c_ln1 = Ops.layernorm_fwd(x, self.params[f'L{l}_g1'], self.params[f'L{l}_b1'])
            a, c_mha = Ops.mha_fwd(x_ln1, self.params[f'L{l}_Wq'], self.params[f'L{l}_Wk'], 
                                   self.params[f'L{l}_Wv'], self.params[f'L{l}_Wo'], self.n_heads)
            out1 = x + a
            cache_layer['ln1'] = c_ln1
            cache_layer['mha'] = c_mha
            
            x_ln2, c_ln2 = Ops.layernorm_fwd(out1, self.params[f'L{l}_g2'], self.params[f'L{l}_b2'])
            f1, c_f1 = Ops.linear_fwd(x_ln2, self.params[f'L{l}_Wf1'], self.params[f'L{l}_bf1'])
            f1_relu = np.maximum(0, f1)
            f2, c_f2 = Ops.linear_fwd(f1_relu, self.params[f'L{l}_Wf2'], self.params[f'L{l}_bf2'])
            out2 = out1 + f2
            
            cache_layer['ln2'] = c_ln2
            cache_layer['f1'] = c_f1
            cache_layer['f1_relu'] = (f1 > 0)
            cache_layer['f2'] = c_f2
            
            caches.append(cache_layer)
            x = out2

        x_last = x[:, -1, :] 
        logits, c_out = Ops.linear_fwd(x_last, self.W_out, self.b_out)
        
        return logits, x, caches, c_out

    def compute_gradients(self, X_chunk, Y_chunk):
        B = X_chunk.shape[0]
        logits, x_final, caches, c_out = self.forward_pass(X_chunk)
        
        logits_shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(logits_shifted)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        
        dlogits = probs.copy()
        dlogits[np.arange(B), Y_chunk] -= 1.0
        dlogits /= B
        
        dx_last, dW_out, db_out = Ops.linear_bwd(dlogits, c_out, self.W_out)
        
        dx = np.zeros_like(x_final)
        dx[:, -1, :] = dx_last
        
        grads = {'W_out': dW_out, 'b_out': db_out}
        for l in reversed(range(self.n_layers)):
            c = caches[l]
            
            df2, dWf2, dbf2 = Ops.linear_bwd(dx, c['f2'], self.params[f'L{l}_Wf2'])
            df1_relu = df2 * c['f1_relu']
            df1, dWf1, dbf1 = Ops.linear_bwd(df1_relu, c['f1'], self.params[f'L{l}_Wf1'])
            dx_ln2, dg2, db2 = Ops.layernorm_bwd(df1, c['ln2'], self.params[f'L{l}_g2'])
            dx1 = dx + dx_ln2
            
            da, dWq, dWk, dWv, dWo = Ops.mha_bwd(dx1, c['mha'])
            dx_ln1, dg1, db1 = Ops.layernorm_bwd(da, c['ln1'], self.params[f'L{l}_g1'])
            dx = dx1 + dx_ln1
            
            grads[f'L{l}_Wf2'] = dWf2; grads[f'L{l}_bf2'] = dbf2
            grads[f'L{l}_Wf1'] = dWf1; grads[f'L{l}_bf1'] = dbf1
            grads[f'L{l}_g2'] = dg2; grads[f'L{l}_b2'] = db2
            grads[f'L{l}_Wq'] = dWq; grads[f'L{l}_Wk'] = dWk
            grads[f'L{l}_Wv'] = dWv; grads[f'L{l}_Wo'] = dWo
            grads[f'L{l}_g1'] = dg1; grads[f'L{l}_b1'] = db1
            
        grads['PE'] = np.sum(dx, axis=0)
        
        d_embeds = dx
        return grads, X_chunk, d_embeds

    def train_batch(self, contexts_batch, targets_batch):
        self.t += 1
        
        grads, X_chunk, d_embeds = self.compute_gradients(contexts_batch, targets_batch)
        
        dE_accum = np.zeros_like(self.E)
        np.add.at(dE_accum, X_chunk, d_embeds)

        self.W_out, self.mW_out, self.vW_out = self._adam_update(self.W_out, self.mW_out, self.vW_out, grads.pop('W_out'))
        self.b_out, self.mb_out, self.vb_out = self._adam_update(self.b_out, self.mb_out, self.vb_out, grads.pop('b_out'))
        
        for k in grads:
            self.params[k], self.m[k], self.v[k] = self._adam_update(self.params[k], self.m[k], self.v[k], grads[k])
            
        self.E, self.mE, self.vE = self._adam_update(self.E, self.mE, self.vE, dE_accum)

    def learn_from_text(self, text):
        tokens = self._clean_and_tokenize(text)
        if len(tokens) < self.context_size + 1:
            return 0
            
        self._expand_vocab_batch(tokens)
        
        padded_tokens = ["<PAD>"] * (self.context_size - 1) + tokens
        X_data, Y_data = [], []
        
        for i in range(len(padded_tokens) - self.context_size):
            context_words = padded_tokens[i : i + self.context_size]
            target_word = padded_tokens[i + self.context_size]
            
            X_data.append([self.word2idx.get(w, 0) for w in context_words])
            Y_data.append(self.word2idx[target_word])
            
        X_data = np.array(X_data, dtype=np.int32)
        Y_data = np.array(Y_data, dtype=np.int32)
        
        num_samples = len(X_data)
        
        if num_samples > 50000:
            epochs = 2
            batch_size = 512
        elif num_samples > 10000:
            epochs = 2
            batch_size = 256
        else:
            epochs = 2
            batch_size = 128

        print(f"    [*] Training on {num_samples:,} connections [CPU (NumPy Native Matrix Ops) | {epochs} Epochs | Batch Size: {batch_size}]")
        
        for epoch in range(epochs):
            indices = np.arange(num_samples)
            np.random.shuffle(indices)
            
            total_batches = (num_samples + batch_size - 1) // batch_size
            
            for b_idx, start_idx in enumerate(range(0, num_samples, batch_size)):
                end_idx = min(start_idx + batch_size, num_samples)
                batch_idx = indices[start_idx:end_idx]
                
                bx = X_data[batch_idx]
                by = Y_data[batch_idx]
                
                self.train_batch(bx, by)
                
                progress = ((b_idx + 1) / total_batches) * 100
                print(f"\r    [Epoch {epoch+1}/{epochs}] Progress: {progress:.1f}%", end="", flush=True)
                
        print("\n    [+] Training complete.")
        return num_samples

    def generate_response(self, input_text, max_len=32, top_k=24, temperature=0.8, repetition_penalty=1.4, min_tokens=12, focus_boost=1.0):
        tokens = self._clean_and_tokenize(input_text)
        if not tokens or self.get_vocab_size() <= 3:
            return "I don't know enough words yet. Please train me using /train or /eat."
            
        context = tokens[-self.context_size:]
        while len(context) < self.context_size:
            context.insert(0, "<PAD>")
            
        response_tokens = []
        
        ignore_words = {
            '.', '!', '?', ',', ';', ':', '<NUM>', '<PAD>', '<UNK>',
            'and', 'or', 'but', 'so', 'for', 'nor', 'yet', 'if', 'because',
            'as', 'while', 'of', 'the', 'a', 'an', 'in', 'on', 'at', 'to',
            'with', 'is', 'are', 'am', 'was', 'were', 'it', 'this', 'that'
        }
        
        for _ in range(max_len):
            context_ids = np.array([self.word2idx.get(w, 0) for w in context], dtype=np.int32).reshape(1, -1)
            
            logits, _, _, _ = self.forward_pass(context_ids)
            logits = logits[0]
            
            if focus_boost > 1.0 and tokens:
                for token in set(tokens):
                    if token in self.word2idx and token not in ignore_words:
                        idx = self.word2idx[token]
                        if logits[idx] > 0:
                            logits[idx] *= focus_boost
                        else:
                            logits[idx] /= focus_boost

            if repetition_penalty != 1.0 and response_tokens:
                for token in set(response_tokens):
                    if token in self.word2idx and token not in ignore_words:
                        idx = self.word2idx[token]
                        if logits[idx] < 0:
                            logits[idx] *= repetition_penalty
                        else:
                            logits[idx] /= repetition_penalty

            temp = max(0.01, temperature)
            logits = logits / temp
            
            probs = np.squeeze(np.exp(logits - np.max(logits)))
            probs = probs / np.sum(probs)
            
            probs[0] = 0.0
            probs[1] = 0.0
            
            if len(response_tokens) < min_tokens:
                for p in ['.', '!', '?', ',', ';', ':', '<NUM>']:
                    if p in self.word2idx:
                        probs[self.word2idx[p]] = 0.0

            probs_sum = np.sum(probs)
            if probs_sum <= 0:
                break
            probs /= probs_sum
            
            effective_top_k = min(top_k, max(1, np.count_nonzero(probs)))
            top_indices = np.argsort(probs)[-effective_top_k:]
            top_probs = probs[top_indices]
            
            if np.sum(top_probs) == 0:
                break
                
            top_probs /= np.sum(top_probs)
            next_id = np.random.choice(top_indices, p=top_probs)
            next_word = self.idx2word[next_id]
            
            response_tokens.append(next_word)
            context.pop(0)
            context.append(next_word)
            
            if len(response_tokens) >= min_tokens and next_word in ['.', '!', '?']:
                break
                
        reply = " ".join(response_tokens)
        reply = re.sub(r'^\s*[^\w<]+', '', reply)
        reply = re.sub(r'([.,!?;:])\1+', r'\1', reply)
        reply = re.sub(r'\s+([.,!?;:])', r'\1', reply)
        
        return reply.capitalize() if reply else "Could not generate a meaningful response."


def save_brain(cortex_obj, filepath=BRAIN_FILE):
    with open(filepath, "wb") as f:
        pickle.dump(cortex_obj, f)


def load_brain(filepath=BRAIN_FILE):
    if os.path.exists(filepath):
        try:
            with open(filepath, "rb") as f:
                cortex_obj = pickle.load(f)
            if not hasattr(cortex_obj, 'mE'):
                print("[!] Outdated brain version detected. Initializing fresh CortexLite instance...")
                return CortexLite()
            return cortex_obj
        except Exception as e:
            print(f"[!] Failed to load brain state ({e}). Initializing fresh CortexLite instance.")
            return CortexLite()
    else:
        return CortexLite()


def print_banner(brain):
    os.system('cls' if os.name == 'nt' else 'clear')
    vocab_s = brain.get_vocab_size()
    param_c = brain.get_param_count()
    
    print("=" * 72)
    print("                               CORTEXLITE")
    print("=" * 72)
    print(f"  Vocabulary Size : {vocab_s:,} unique words")
    print(f"  Parameter Count : {param_c:,} active parameters")
    print("=" * 72)
    print(" Commands:")
    print("   /eat                            -> Eat 1 random Simple Wikipedia article")
    print("   /eat <number>                   -> Eat N random Simple Wikipedia articles (e.g. /eat 5)")
    print("   /eat random <number>            -> Eat N random Simple Wikipedia articles")
    print("   /eat <topic>                    -> Search & eat top Simple Wikipedia article for topic")
    print("   /eat <topic> <number>           -> Search & eat top N Simple Wikipedia articles (e.g. /eat physics 5)")
    print("   /train                          -> Switch to interactive text training mode")
    print("   /stoptrain                      -> Switch back to interactive chat mode")
    print("   /stats                          -> Print neural vocabulary & model statistics")
    print("   /save                           -> Save current brain to disk")
    print("   /clear                          -> Reset neural model memory completely")
    print("   /exit                           -> Save brain state and exit program")
    print("=" * 72)


def main():
    brain = load_brain()
    print_banner(brain)

    is_training_mode = False

    while True:
        try:
            vocab_s = brain.get_vocab_size()
            param_c = brain.get_param_count()
            mode_indicator = "[TRAIN] " if is_training_mode else ""
            
            user_input = input(f"\n{mode_indicator} > ").strip()
            if not user_input:
                continue

            cmd_lower = user_input.lower()

            if cmd_lower == '/exit':
                print("[*] Saving brain state...")
                save_brain(brain)
                print("[+] Brain saved successfully. Goodbye!")
                sys.exit(0)

            elif cmd_lower == '/train':
                is_training_mode = True
                print("[!] Training mode active. Paste your text directly to train.")
                continue

            elif cmd_lower == '/stoptrain':
                is_training_mode = False
                print("[!] Training mode disabled. Interactive chat mode active.")
                continue

            elif cmd_lower == '/save':
                save_brain(brain)
                print(f"[+] CortexLite brain saved successfully to '{BRAIN_FILE}'.")
                continue

            elif cmd_lower == '/clear':
                brain = CortexLite()
                print("[!] Model brain wiped successfully.")
                continue

            elif cmd_lower == '/stats':
                print(f"\n--- CortexLite Neural Statistics ---")
                print(f"Vocabulary Size : {brain.get_vocab_size():,} words")
                print(f"Parameter Count : {brain.get_param_count():,} parameters")
                print(f"Architecture    : Transformer (Causal)")
                print(f"Layers          : {brain.n_layers}")
                print(f"Attention Heads : {brain.n_heads}")
                print(f"Embedding Dim   : {brain.embed_dim}")
                print(f"Hidden Dim      : {brain.hidden_dim}")
                print(f"Context Size    : {brain.context_size}")
                print(f"Backend         : CPU Native (NumPy Optimization)")
                continue

            elif cmd_lower.startswith('/eat'):
                raw_arg = user_input[4:].strip()
                tokens = raw_arg.split()
                
                count = 1
                topic = None
                
                if not tokens:
                    count = 1
                    topic = None
                elif len(tokens) == 1:
                    if tokens[0].isdigit():
                        count = int(tokens[0])
                        topic = None
                    else:
                        count = 1
                        topic = tokens[0]
                else:
                    if tokens[-1].isdigit():
                        count = int(tokens[-1])
                        topic_words = tokens[:-1]
                    else:
                        count = 1
                        topic_words = tokens
                    
                    if len(topic_words) == 1 and topic_words[0].lower() == "random":
                        topic = None
                    else:
                        topic = " ".join(topic_words)

                if topic:
                    print(f"\n[*] Searching Simple Wikipedia for '{topic}' (fetching up to {count} articles)...")
                    titles = WikipediaFetcher.search_titles(topic, limit=count)
                    
                    if not titles:
                        titles = [topic]

                    print(f"[*] Downloading {len(titles)} articles asynchronously...")
                    fetched_articles = []
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(10, len(titles))) as executor:
                        future_to_title = {executor.submit(WikipediaFetcher.fetch_article, t): t for t in titles}
                        for future in concurrent.futures.as_completed(future_to_title):
                            art_title, text = future.result()
                            if text:
                                fetched_articles.append((art_title, text))

                    for i, (art_title, text) in enumerate(fetched_articles, 1):
                        learned = brain.learn_from_text(text)
                        if learned > 0:
                            save_brain(brain)
                            print(f"    [{i}/{len(fetched_articles)}] Eaten: '{art_title}' ({learned:,} connections).")
                        else:
                            print(f"    [{i}/{len(fetched_articles)}] Skipped / Not found: '{art_title}'")
                        
                    print(f"\n[+] Topic eating finished! Updated Vocab Size: {brain.get_vocab_size():,} words.")
                else:
                    print(f"\n[*] Downloading {count} random Simple Wikipedia article(s) asynchronously...")
                    fetched_articles = []
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(10, count)) as executor:
                        futures = [executor.submit(WikipediaFetcher.fetch_article) for _ in range(count)]
                        for future in concurrent.futures.as_completed(futures):
                            title, text = future.result()
                            if text:
                                fetched_articles.append((title, text))

                    for i, (title, text) in enumerate(fetched_articles, 1):
                        learned = brain.learn_from_text(text)
                        if learned > 0:
                            save_brain(brain)
                            print(f"    [{i}/{len(fetched_articles)}] Eaten: '{title}' ({learned:,} connections).")
                        else:
                            print(f"    [{i}/{len(fetched_articles)}] Failed to retrieve article.")

                    print(f"\n[+] Finished eating! Updated Vocab Size: {brain.get_vocab_size():,} words.")
                continue

            if is_training_mode:
                learned = brain.learn_from_text(user_input)
                if learned > 0:
                    save_brain(brain)
                    print(f"    [+] Successfully trained on text and saved to disk.")
            else:
                reply = brain.generate_response(user_input)
                print(f"\nCortexLite (V: {vocab_s:,} | Param: {param_c:,}): {reply}")

        except KeyboardInterrupt:
            print("\n[!] Emergency exit detected. Saving brain...")
            save_brain(brain)
            print("[+] Saved successfully. Goodbye!")
            break
        except Exception as e:
            print(f"\n[!] Unexpected Error: {e}")

if __name__ == "__main__":
    main()
