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

BRAIN_FILE = "CortexLite.brain"


class WikipediaFetcher:
    API_URL = "https://simple.wikipedia.org/w/api.php"
    USER_AGENT = "CortexLiteEngine/2.0 (Educational AI Project; Safe Crawler)"

    @staticmethod
    def _make_request(params, retries=3):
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
    def search_titles(query, limit=5):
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


class CortexLite:
    def __init__(self, embed_dim=128, hidden_dim=256, context_size=8, lr=0.0015):
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.context_size = context_size
        self.lr = lr
        
        self.word2idx = {"<UNK>": 0, "<PAD>": 1, "<NUM>": 2}
        self.idx2word = {0: "<UNK>", 1: "<PAD>", 2: "<NUM>"}
        
        vocab_size = len(self.word2idx)
        
        self.E = np.random.randn(vocab_size, self.embed_dim).astype(np.float32) * 0.1 
        self.W1 = np.random.randn(self.context_size * self.embed_dim, self.hidden_dim).astype(np.float32) * 0.1
        self.b1 = np.zeros((1, self.hidden_dim), dtype=np.float32)
        self.W2 = np.random.randn(self.hidden_dim, vocab_size).astype(np.float32) * 0.1
        self.b2 = np.zeros((1, vocab_size), dtype=np.float32)

        self.mE, self.vE = np.zeros_like(self.E), np.zeros_like(self.E)
        self.mW1, self.vW1 = np.zeros_like(self.W1), np.zeros_like(self.W1)
        self.mb1, self.vb1 = np.zeros_like(self.b1), np.zeros_like(self.b1)
        self.mW2, self.vW2 = np.zeros_like(self.W2), np.zeros_like(self.W2)
        self.mb2, self.vb2 = np.zeros_like(self.b2), np.zeros_like(self.b2)
        self.t = 0

    def get_vocab_size(self):
        return len(self.word2idx)

    def get_param_count(self):
        return int(self.E.size + self.W1.size + self.b1.size + self.W2.size + self.b2.size)

    def _clean_and_tokenize(self, text):
        text = text.lower()
        text = re.sub(r'http\S+|www\.\S+|doi:\S+|wayback\S+|archived\S+|isbn\S+', '', text)
        text = re.sub(r'\[\d+\]', '', text)
        text = re.sub(r'\b\d+\b', '<NUM>', text)
        tokens = re.findall(r"[\w']+|[.,!?;:]", text)
        return [t for t in tokens if len(t) > 1 or t in ".,!?;:" or t == "<NUM>"]

    def _expand_vocab_batch(self, new_words):
        unique_new = [w for w in set(new_words) if w not in self.word2idx]
        if not unique_new:
            return

        num_new = len(unique_new)
        
        new_E_rows = np.random.randn(num_new, self.embed_dim).astype(np.float32) * 0.1
        self.E = np.vstack([self.E, new_E_rows])
        self.mE = np.vstack([self.mE, np.zeros((num_new, self.embed_dim), dtype=np.float32)])
        self.vE = np.vstack([self.vE, np.zeros((num_new, self.embed_dim), dtype=np.float32)])
        
        new_W2_cols = np.random.randn(self.hidden_dim, num_new).astype(np.float32) * 0.1
        self.W2 = np.hstack([self.W2, new_W2_cols])
        self.mW2 = np.hstack([self.mW2, np.zeros((self.hidden_dim, num_new), dtype=np.float32)])
        self.vW2 = np.hstack([self.vW2, np.zeros((self.hidden_dim, num_new), dtype=np.float32)])
        
        self.b2 = np.hstack([self.b2, np.zeros((1, num_new), dtype=np.float32)])
        self.mb2 = np.hstack([self.mb2, np.zeros((1, num_new), dtype=np.float32)])
        self.vb2 = np.hstack([self.vb2, np.zeros((1, num_new), dtype=np.float32)])
        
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

    def train_batch(self, contexts_batch, targets_batch):
        B = contexts_batch.shape[0]
        self.t += 1
        
        embeds = self.E[contexts_batch] 
        X = embeds.reshape(B, -1) 
        
        H = np.tanh(np.dot(X, self.W1) + self.b1) 
        logits = np.dot(H, self.W2) + self.b2 
        
        logits_shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(logits_shifted)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        
        dlogits = probs.copy()
        dlogits[np.arange(B), targets_batch] -= 1.0
        dlogits /= B
        
        dW2 = np.dot(H.T, dlogits)
        db2 = np.sum(dlogits, axis=0, keepdims=True)
        
        dH = np.dot(dlogits, self.W2.T) * (1 - H**2)
        dW1 = np.dot(X.T, dH)
        db1 = np.sum(dH, axis=0, keepdims=True)
        
        dX = np.dot(dH, self.W1.T)
        d_embeds = dX.reshape(B, self.context_size, self.embed_dim)
        
        self.W2, self.mW2, self.vW2 = self._adam_update(self.W2, self.mW2, self.vW2, dW2)
        self.b2, self.mb2, self.vb2 = self._adam_update(self.b2, self.mb2, self.vb2, db2)
        self.W1, self.mW1, self.vW1 = self._adam_update(self.W1, self.mW1, self.vW1, dW1)
        self.b1, self.mb1, self.vb1 = self._adam_update(self.b1, self.mb1, self.vb1, db1)
        
        dE_accum = np.zeros_like(self.E)
        np.add.at(dE_accum, contexts_batch, d_embeds)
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
        
        if num_samples > 100000:
            epochs = 2
            batch_size = 1024
        elif num_samples > 30000:
            epochs = 3
            batch_size = 512
        else:
            epochs = 5
            batch_size = 256

        print(f"    [*] Training on {num_samples:,} connections [CPU (NumPy) | {epochs} Epochs | Batch Size: {batch_size}]")
        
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

    def generate_response(self, input_text, max_len=30, top_k=8, temperature=0.4, repetition_penalty=1.2, min_tokens=3, focus_boost=1.5):
        tokens = self._clean_and_tokenize(input_text)
        if not tokens or self.get_vocab_size() <= 3:
            return "I don't know enough words yet. Please train me using /train or /eat."
            
        context = tokens[-self.context_size:]
        while len(context) < self.context_size:
            context.insert(0, "<PAD>")
            
        response_tokens = []
        
        for _ in range(max_len):
            context_ids = np.array([self.word2idx.get(w, 0) for w in context], dtype=np.int32)
            embeds = self.E[context_ids]
            X = embeds.flatten().reshape(1, -1)
            
            H = np.tanh(np.dot(X, self.W1) + self.b1)
            logits = np.dot(H, self.W2) + self.b2
            
            if focus_boost > 1.0 and tokens:
                for token in set(tokens):
                    if token in self.word2idx and token not in ['.', '!', '?', ',', ';', ':', '<NUM>', '<PAD>', '<UNK>']:
                        idx = self.word2idx[token]
                        if logits[0, idx] > 0:
                            logits[0, idx] *= focus_boost
                        else:
                            logits[0, idx] /= focus_boost

            if repetition_penalty != 1.0 and response_tokens:
                for token in set(response_tokens):
                    if token in self.word2idx:
                        idx = self.word2idx[token]
                        if logits[0, idx] < 0:
                            logits[0, idx] *= repetition_penalty
                        else:
                            logits[0, idx] /= repetition_penalty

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
                print(f"Embedding Dim   : {brain.embed_dim}")
                print(f"Hidden Dim      : {brain.hidden_dim}")
                print(f"Context Size    : {brain.context_size}")
                print(f"Backend         : CPU Native (NumPy)")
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

                    for i, t in enumerate(titles, 1):
                        art_title, text = WikipediaFetcher.fetch_article(t)
                        if text:
                            learned = brain.learn_from_text(text)
                            if learned > 0:
                                save_brain(brain)
                                print(f"    [{i}/{len(titles)}] Eaten: '{art_title}' ({learned:,} connections).")
                        else:
                            print(f"    [{i}/{len(titles)}] Skipped / Not found: '{t}'")
                        
                        if i < len(titles):
                            time.sleep(0.5)

                    print(f"\n[+] Topic eating finished! Updated Vocab Size: {brain.get_vocab_size():,} words.")
                else:
                    print(f"\n[*] Eating {count} random Simple Wikipedia article(s)...")
                    for i in range(1, count + 1):
                        title, text = WikipediaFetcher.fetch_article()
                        if text:
                            learned = brain.learn_from_text(text)
                            if learned > 0:
                                save_brain(brain)
                                print(f"    [{i}/{count}] Eaten: '{title}' ({learned:,} connections).")
                        else:
                            print(f"    [{i}/{count}] Failed to retrieve article.")

                        if i < count:
                            time.sleep(1.5)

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
