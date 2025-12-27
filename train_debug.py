from src.datasets import build_vocab_polars

vocab = build_vocab_polars("data/order_products__prior.csv", min_count=50)
print("Vocab size:", len(vocab.idx2pid))
print("Top-5 product_ids:", vocab.idx2pid[:5])
print("Top-5 freqs:", vocab.freqs[:5].tolist())