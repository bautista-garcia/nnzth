from tinygrad import Tensor, TinyJit
from tinygrad.dtype import dtypes
import tinygrad.nn as nn 

# hyperparameters
batch_size = 64 # how many independent sequences will we process in parallel?
block_size = 256 # what is the maximum context length for predictions?
max_iters = 500
eval_interval = 500
learning_rate = 3e-4
eval_iters = 200
n_embd = 192 
n_head = 6
n_layer = 2
dropout = 0.2

Tensor.manual_seed(1337)

# Shakespeare source
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Chars
chars = sorted(list(set(text)))
vocab_size = len(chars)
# Mappings: Chars <-> Tokens
stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i,ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# Train and Test
data = Tensor(encode(text), dtype=dtypes.long)
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

# Random batches
offsets = Tensor.arange(block_size, dtype=dtypes.int).reshape(1, -1)  # (1, T)
def get_batch(split):
    data = train_data if split == 'train' else val_data   # (N,)
    N = data.shape[0]
    # starts in [0, N - block_size)   (high is exclusive)
    starts = Tensor.randint((batch_size,), low=0, high=N - block_size, dtype=dtypes.int).reshape(-1, 1)  # (B,1)
    idx = starts + offsets                        # (B,T)
    x = data[idx]                                 # gather → (B,T)
    y = data[idx + 1]                             # next-token targets → (B,T)
    return x, y

@Tensor.train(False)
@Tensor.test()
def estimate_loss():
    out = {}
    for split in ['train', 'val']:
        losses = Tensor.zeros(eval_iters, dtype=dtypes.float).contiguous()
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    return out

class Dropout:
    def __init__(self, p=0.5):
        self.p = p 

    def __call__(self, x):
        return Tensor.dropout(x, self.p)

class LayerNorm:
    def __init__(self, dim, eps=1e-5):
        self.eps = eps
        self.gamma = Tensor.ones(dim)
        self.beta = Tensor.zeros(dim)
  
    def __call__(self, x):
        # calculate the forward pass
        xmean = x.mean(1, keepdim=True) # batch mean
        xvar = x.var(1, keepdim=True) # batch variance
        xhat = (x - xmean) / Tensor.sqrt(xvar + self.eps) # normalize to unit variance
        self.out = self.gamma * xhat + self.beta
        return self.out
  
class Head:
    def __init__(self, head_size):
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.tril = Tensor.tril(Tensor.ones((block_size, block_size)))
        self.dropout = Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x) # (B, T, H)
        q = self.query(x) # (B, T, H)
        # Attention scores (affinities)
        wei = q @ k.transpose(-2, -1) * C**-0.5 # (B, T, H) @ (B, H, T) = (B, T, T)
        wei = wei.masked_fill((self.tril[:T, :T] == 0), float('-inf'))
        wei = wei.softmax(-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out
    
    def __call__(self, x):
        return self.forward(x)

class MultiHeadAttention:
    def __init__(self, num_heads, head_size):
        self.heads = [Head(head_size) for _ in range(num_heads)]
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = Dropout(dropout)

    def forward(self, x):
        out = Tensor.cat(*[h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out
    
    def __call__(self, x):
        return self.forward(x)

    
class FeedForward:
    def __init__(self, n_embd):
        self.net = [nn.Linear(n_embd, 4 * n_embd), Tensor.relu, nn.Linear(4 * n_embd, n_embd), Dropout(dropout)]

    def forward(self, x: Tensor):
        return x.sequential(self.net)
    
    def __call__(self, x):
        return self.forward(x)
    
class Block:
    def __init__(self, n_embd, n_head):
        head_size = n_embd // n_head 
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = LayerNorm(n_embd)
        self.ln2 = LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x)) 
        return x 
    
    def __call__(self, x):
        return self.forward(x)
        
class BigramLanguageModel:

    def __init__(self):
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd) # Embedding: char -> T(n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd) # Embedding: pos(token) -> T(n_embd)
        self.blocks = [Block(n_embd, n_head=n_head) for _ in range(n_layer)]
        self.ln_f = LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size) 

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx) # (B, T, C)
        pos_emb = self.position_embedding_table(Tensor.arange(T)) # (T, C)
        x = tok_emb + pos_emb 
        x = x.sequential(self.blocks)
        logits = self.lm_head(x) # (B, T, vocab_size)
        if targets is None:
            loss = None
        else: 
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = Tensor.cross_entropy(logits, targets)
        return logits, loss
    
    def __call__(self, idx, targets=None):
        return self.forward(idx,targets)
    
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond) # (4, 8, 65) -> For each B, creates an extra T (logits of vocab_size for next prediction)
            logits = logits[:, -1, :] # B * C (predictions, 1 x example in batch)
            probs = Tensor.softmax(logits, axis=-1) # Softmax across C (p-distr)
            idx_next = Tensor.multinomial(probs, num_samples=1) # Sample for each example in batch
            idx = idx.cat((idx_next), dim=1) # B, T + 1
        return idx


model = BigramLanguageModel()
optimizer = nn.optim.AdamW(nn.state.get_parameters(model), lr=1e-3)

@TinyJit
def train_step(xb, yb):
    logits, loss = model(xb, yb)     
    optimizer.zero_grad()
    loss.backward()
    return logits, loss    




for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train'].item():.4f}, val loss {losses['val'].item():.4f}")
        Tensor.training = True

    xb, yb = get_batch('train')
    with Tensor.train():             
        logits, loss = train_step(xb, yb)  
    optimizer.step()


# generate from the model
context = Tensor.zeros((1, 1), dtype=dtypes.long)
print(decode(model.generate(context, max_new_tokens=500)[0].tolist()))



