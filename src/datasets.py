from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import polars as pl
import torch
import numpy as np

import random
from typing import Iterator, List, Optional

import polars as pl
from torch.utils.data import IterableDataset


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
        .select("product_id")       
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



class InstacartBasketsPolars(IterableDataset):
    """
    Streams Instacart order_products CSV and yields baskets:
      List[int]  (vocab indices)

    Voraussetzung: CSV ist nach order_id sortiert / gruppiert (ist bei Instacart i.d.R. der Fall).
    Wenn nicht, musst du vorher einmal sortieren (siehe Hinweis unten).
    """

    def __init__(
        self,
        order_products_csv: str,
        vocab,
        batch_size: int = 500_000,
        dedupe_within_order: bool = True,
        max_items_per_order: Optional[int] = None,
        seed: int = 42,
    ):
        super().__init__()
        self.path = order_products_csv
        self.vocab = vocab
        self.batch_size = batch_size
        self.dedupe = dedupe_within_order
        self.max_items = max_items_per_order
        self.rng = random.Random(seed)

    def __iter__(self) -> Iterator[List[int]]:
        # Polars batched reader (BatchedCsvReader)
        reader = pl.read_csv_batched(self.path, batch_size=self.batch_size)

        prev_oid = None
        items: List[int] = []

        def flush(order_items: List[int]) -> Optional[List[int]]:
            if not order_items:
                return None
            if self.dedupe:
                # stable dedupe (preserves first occurrence order)
                order_items = list(dict.fromkeys(order_items))
            if self.max_items is not None and len(order_items) > self.max_items:
                order_items = self.rng.sample(order_items, k=self.max_items)
            return order_items if len(order_items) >= 2 else None

        while True:
            batches = reader.next_batches(1)   # <- liefert list[DataFrame] oder None
            if batches is None:
                break

            df = pl.concat(batches)            # <- wir wollen genau EIN DataFrame pro Iteration
            df = df.select(["order_id", "product_id"])

            oids = df["order_id"].to_numpy()
            pids = df["product_id"].to_numpy()

            for oid, pid in zip(oids, pids):
                pid_int = int(pid)
                idx = self.vocab.pid2idx.get(pid_int)
                if idx is None:
                    continue

                if prev_oid is None:
                    prev_oid = oid

                if oid != prev_oid:
                    out = flush(items)
                    if out is not None:
                        yield out
                    items = []
                    prev_oid = oid

                items.append(idx)

        # tail flush wie gehabt
        out = flush(items)
        if out is not None:
            yield out

import random
import torch
from torch.utils.data import IterableDataset

class SGNSamples(IterableDataset):
    """Generate SGNS training samples from baskets.
    Yields: (center_idx, pos_idx, neg_idxs[K], weight)
    """

    def __init__(
        self,
        baskets: IterableDataset,
        vocab,
        num_negatives: int = 10,
        noise_power: float = 0.75,
        max_context_per_center: int = 15,
        weight_by_basket_len: bool = True,
        seed: int = 123,
    ):
        super().__init__()
        self.baskets = baskets
        self.vocab = vocab
        self.K = num_negatives
        self.max_ctx = max_context_per_center
        self.weight_by_len = weight_by_basket_len
        self.rng = random.Random(seed)

        probs = (vocab.freqs ** noise_power)
        self.noise_probs = probs / probs.sum()

    def _sample_negs(self, avoid: set[int]) -> torch.Tensor:
        negs = torch.multinomial(self.noise_probs, self.K, replacement=True)
        for i in range(self.K):
            while int(negs[i]) in avoid:
                negs[i] = torch.multinomial(self.noise_probs, 1, replacement=True)[0]
        return negs

    def __iter__(self):
        for basket in self.baskets:
            n = len(basket)
            if n < 2:
                continue

            w = (1.0 / (n - 1)) if self.weight_by_len else 1.0
            basket_set = set(basket)

            for center in basket:
                ctx = [x for x in basket if x != center]
                if len(ctx) > self.max_ctx:
                    ctx = self.rng.sample(ctx, k=self.max_ctx)

                for pos in ctx:
                    negs = self._sample_negs(basket_set)
                    yield center, pos, negs, w