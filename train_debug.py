import torch
from torch.utils.data import DataLoader

from src.datasets import build_vocab_polars, InstacartBasketsPolars, SGNSamples


def collate_sgns(batch):
    centers = torch.tensor([x[0] for x in batch], dtype=torch.long)
    pos = torch.tensor([x[1] for x in batch], dtype=torch.long)
    neg = torch.stack([x[2] for x in batch], dim=0)  # [B, K]
    w = torch.tensor([x[3] for x in batch], dtype=torch.float32)
    return centers, pos, neg, w


vocab = build_vocab_polars("data/order_products__prior.csv", min_count=50)
print("Vocab size:", len(vocab.idx2pid))
print("Top-5 product_ids:", vocab.idx2pid[:5])
print("Top-5 freqs:", vocab.freqs[:5].tolist())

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

loader = DataLoader(sgns_ds, batch_size=2048, collate_fn=collate_sgns)

centers, pos, neg, w = next(iter(loader))
print("centers", centers.shape)
print("pos    ", pos.shape)
print("neg    ", neg.shape)
print("w      ", w.shape)
print("example:", centers[0].item(), pos[0].item(), neg[0][:5].tolist(), float(w[0].item()))