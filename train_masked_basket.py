import random
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from src.datasets import build_vocab_polars, InstacartBasketsPolars

torch.set_default_dtype(torch.float32)


# ----------------------------
# Dataset: one masked sample per basket
# ----------------------------
class MaskedBasketSamples(IterableDataset):
    """
    Yields: (ctx_items, target_item)
      ctx_items: List[int]  (vocab indices, variable length)
      target_item: int      (vocab index)
    """

    def __init__(self, baskets: IterableDataset, max_context_items: int = 50, seed: int = 123):
        super().__init__()
        self.baskets = baskets
        self.max_context_items = max_context_items
        self.rng = random.Random(seed)

    def __iter__(self):
        for basket in self.baskets:
            if len(basket) < 2:
                continue
            target = self.rng.choice(basket)
            ctx = [x for x in basket if x != target]
            if len(ctx) > self.max_context_items:
                ctx = self.rng.sample(ctx, k=self.max_context_items)
            yield ctx, target


def collate_masked(batch: List[Tuple[List[int], int]], pad_id: int):
    ctxs, targets = zip(*batch)
    lens = torch.tensor([len(c) for c in ctxs], dtype=torch.long)
    maxlen = int(lens.max().item())

    ctx = torch.full((len(ctxs), maxlen), pad_id, dtype=torch.long)
    for i, c in enumerate(ctxs):
        ctx[i, : len(c)] = torch.tensor(c, dtype=torch.long)

    targets = torch.tensor(targets, dtype=torch.long)
    return ctx, lens, targets


# ----------------------------
# Model: simple set encoder (mean pooling) + in-batch negatives
# ----------------------------
class MaskedBasketModel(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 128, pad_id: int = None):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = vocab_size if pad_id is None else pad_id

        # +1 for PAD
        self.emb = nn.Embedding(vocab_size + 1, dim)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.01)

        # light projection helps sometimes
        self.proj = nn.Linear(dim, dim, bias=False)

    def encode_context(self, ctx_ids: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        # ctx_ids: [B, L]
        x = self.emb(ctx_ids)  # [B, L, D]
        mask = (ctx_ids != self.pad_id).unsqueeze(-1)  # [B, L, 1]
        x = x * mask
        summed = x.sum(dim=1)  # [B, D]
        denom = lens.clamp_min(1).unsqueeze(1).to(summed.dtype)
        h = summed / denom
        h = self.proj(h)
        h = F.normalize(h, dim=1)
        return h

    def item_vectors(self, item_ids: torch.Tensor) -> torch.Tensor:
        v = self.emb(item_ids)  # [B, D] or [V, D]
        v = self.proj(v)
        v = F.normalize(v, dim=-1)
        return v


def inbatch_nce_loss(model: MaskedBasketModel, ctx_ids, lens, targets) -> torch.Tensor:
    """
    In-batch negatives:
      - each example's target is the positive for its context (diagonal)
      - other targets in the batch are negatives
    """
    h = model.encode_context(ctx_ids, lens)  # [B, D]
    v = model.item_vectors(targets)         # [B, D]
    logits = h @ v.T                        # [B, B]
    labels = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, labels)


def main():
    # Device (Mac: MPS)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print("device:", device)

    # Vocab
    vocab = build_vocab_polars("data/order_products__prior.csv", min_count=50)
    V = len(vocab.idx2pid)
    pad_id = V
    print("Vocab size:", V)

    # Baskets (same as before)
    baskets = InstacartBasketsPolars(
        "data/order_products__prior.csv",
        vocab=vocab,
        batch_size=200_000,
        max_items_per_order=80,
    )

    # Masked samples
    masked_ds = MaskedBasketSamples(baskets=baskets, max_context_items=50, seed=123)

    loader = DataLoader(
        masked_ds,
        batch_size=512,  # in-batch negatives like bigger batches; adjust if slow/oom
        collate_fn=lambda b: collate_masked(b, pad_id=pad_id),
        num_workers=0,
    )

    # Model
    model = MaskedBasketModel(vocab_size=V, dim=128, pad_id=pad_id).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

    model.train()
    steps = 5000
    log_every = 200
    running = 0.0

    it = iter(loader)
    for step in range(1, steps + 1):
        ctx_ids, lens, targets = next(it)
        ctx_ids = ctx_ids.to(device)
        lens = lens.to(device)
        targets = targets.to(device)

        opt.zero_grad(set_to_none=True)
        loss = inbatch_nce_loss(model, ctx_ids, lens, targets)
        loss.backward()
        opt.step()

        running += float(loss.item())
        if step % log_every == 0:
            print(f"step {step:5d} | loss {running / log_every:.4f}")
            running = 0.0

    # Save item embeddings (use the item vectors)
    with torch.no_grad():
        item_ids = torch.arange(V, dtype=torch.long, device=device)
        emb = model.item_vectors(item_ids).detach().cpu()  # [V, D]

    torch.save({"emb": emb, "idx2pid": vocab.idx2pid}, "embeddings_masked.pt")
    print("Saved embeddings_masked.pt")


if __name__ == "__main__":
    main()