from dataclasses import dataclass
from typing import Dict, List
import polars as pl
import torch


@dataclass
class Vocab:
    pid2idx: Dict[int, int]
    idx2pid: List[int]
    freqs: torch.Tensor   # [V]
    total: float


def build_vocab_polars(
    order_products_csv: str,
    min_count: int = 50,
) -> Vocab:

    lf = (
        pl.scan_csv(order_products_csv)
        .select("product_id")              # ✅ HIER
        .group_by("product_id")
        .agg(pl.len().alias("cnt"))
        .filter(pl.col("cnt") >= min_count)
        .sort("cnt", descending=True)
    )

    df = lf.collect(streaming=True)

    idx2pid = df["product_id"].to_list()
    freqs_list = df["cnt"].to_list()

    pid2idx = {int(pid): i for i, pid in enumerate(idx2pid)}
    freqs = torch.tensor(freqs_list, dtype=torch.float32)
    total = float(freqs.sum().item())

    return Vocab(
        pid2idx=pid2idx,
        idx2pid=[int(x) for x in idx2pid],
        freqs=freqs,
        total=total,
    )