import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.datasets import build_vocab_polars, InstacartBasketsPolars, SGNSamples

torch.set_default_dtype(torch.float32)


def collate_sgns(batch):
    centers = torch.tensor([x[0] for x in batch], dtype=torch.long)
    pos = torch.tensor([x[1] for x in batch], dtype=torch.long)
    neg = torch.stack([x[2] for x in batch], dim=0)  # [B, K]
    w = torch.tensor([x[3] for x in batch], dtype=torch.float32)
    return centers, pos, neg, w


class SGNS(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 128):
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, dim)
        self.out_embed = nn.Embedding(vocab_size, dim)

        # gute Default-Init (word2vec-ish)
        nn.init.normal_(self.in_embed.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.out_embed.weight, mean=0.0, std=0.01)

    def forward(self, centers, pos, neg):
        """
        centers: [B]
        pos:     [B]
        neg:     [B, K]
        returns:
          pos_score: [B]
          neg_score: [B, K]
        """
        v = self.in_embed(centers)           # [B, D]
        u_pos = self.out_embed(pos)          # [B, D]
        u_neg = self.out_embed(neg)          # [B, K, D]

        pos_score = (v * u_pos).sum(dim=-1)  # [B]
        neg_score = (u_neg * v.unsqueeze(1)).sum(dim=-1)  # [B, K]
        return pos_score, neg_score

    def embeddings(self, mode: str = "in"):
        if mode == "in":
            return self.in_embed.weight
        if mode == "out":
            return self.out_embed.weight
        if mode == "avg":
            return 0.5 * (self.in_embed.weight + self.out_embed.weight)
        raise ValueError("mode must be in|out|avg")


def sgns_loss(pos_score, neg_score, weight=None):
    """
    pos_score: [B]
    neg_score: [B, K]
    weight:    [B] or None
    """
    # -log σ(pos)  and  -sum log σ(-neg)
    pos_loss = -F.logsigmoid(pos_score)          # [B]
    neg_loss = -F.logsigmoid(-neg_score).sum(1)  # [B]

    loss = pos_loss + neg_loss                   # [B]
    if weight is not None:
        loss = loss * weight
    return loss.mean()


def main():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("device:", device)

    # 1) Vocab
    vocab = build_vocab_polars("data/order_products__prior.csv", min_count=50)
    V = len(vocab.idx2pid)
    print("Vocab size:", V)

    # 2) Datasets
    baskets = InstacartBasketsPolars(
        "data/order_products__prior.csv",
        vocab=vocab,
        batch_size=200_000,
        max_items_per_order=80,
    )

    sgns_ds = SGNSamples(
        baskets=baskets,
        vocab=vocab,
        num_negatives=10,
        max_context_per_center=15,
        weight_by_basket_len=True,
    )

    loader = DataLoader(
        sgns_ds,
        batch_size=2048,
        collate_fn=collate_sgns,
        num_workers=0,  # später ggf. erhöhen, wenn alles stabil läuft
    )

    # 3) Model + Optimizer
    model = SGNS(vocab_size=V, dim=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

    # 4) Training Loop (wir laufen über N steps, da IterableDataset "endlos" ist)
    model.train()
    log_every = 200
    steps = 5000

    running = 0.0
    it = iter(loader)

    for step in range(1, steps + 1):
        centers, pos, neg, w = next(it)
        centers = centers.to(device)
        pos = pos.to(device)
        neg = neg.to(device)
        w = w.to(device)

        opt.zero_grad(set_to_none=True)
        pos_score, neg_score = model(centers, pos, neg)
        loss = sgns_loss(pos_score, neg_score, weight=w)
        loss.backward()
        opt.step()

        running += float(loss.item())

        if step % log_every == 0:
            print(f"step {step:5d} | loss {running / log_every:.4f}")
            running = 0.0

    # 5) Save embeddings
    emb = model.embeddings("avg").detach().cpu()
    torch.save({"emb": emb, "idx2pid": vocab.idx2pid}, "embeddings.pt")
    print("Saved embeddings.pt")


if __name__ == "__main__":
    main()