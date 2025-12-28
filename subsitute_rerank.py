import math
from collections import defaultdict
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
import polars as pl

from src.datasets import build_vocab_polars, InstacartBasketsPolars


# ----------------------------
# 1) Load embeddings + normalize
# ----------------------------
ckpt = torch.load("embeddings.pt", map_location="cpu")
emb = ckpt["emb"]          # [V, D]
idx2pid = ckpt["idx2pid"]  # list[int]
pid2idx = {pid: i for i, pid in enumerate(idx2pid)}
emb_norm = F.normalize(emb, dim=1)


# ----------------------------
# 2) Load metadata + join (products + aisles + departments)
# ----------------------------
products = pl.read_csv("data/products.csv")
aisles = pl.read_csv("data/aisles.csv")
departments = pl.read_csv("data/departments.csv")

products_enriched = (
    products
    .join(aisles, on="aisle_id", how="left")
    .join(departments, on="department_id", how="left")
    .select(["product_id", "product_name", "aisle_id", "aisle", "department_id", "department"])
)

pid2meta = {r["product_id"]: r for r in products_enriched.iter_rows(named=True)}

# idx -> aisle_id lookup (fast)
idx2aisle = [pid2meta[pid]["aisle_id"] if pid in pid2meta else None for pid in idx2pid]


# ----------------------------
# 3) Co-occurrence counting within aisle (streaming)
# ----------------------------
def build_cooccurrence_within_aisle(
    baskets_ds,
    idx2aisle: List[int],
    max_per_aisle_in_basket: int = 30,
) -> Tuple[Dict[int, int], Dict[Tuple[int, int], int]]:
    """
    Counts:
      item_count[i]  (#baskets containing i)
      pair_count[(i,j)]  (#baskets containing both i and j), only if same aisle

    Notes:
      - We count co-occurrence at basket-level (set), not multiplicity.
      - We cap per-aisle items within one basket to avoid O(L^2) explosions on big baskets.
    """
    item_count = defaultdict(int)
    pair_count = defaultdict(int)

    for basket in baskets_ds:
        # basket is List[int] vocab indices, already deduped by your dataset
        # Count items (basket-level)
        for i in basket:
            item_count[i] += 1

        # Group items by aisle within this basket
        aisle2items = defaultdict(list)
        for i in basket:
            a = idx2aisle[i]
            if a is not None:
                aisle2items[a].append(i)

        # Count pairs only within same aisle
        for a, items in aisle2items.items():
            if len(items) < 2:
                continue
            if len(items) > max_per_aisle_in_basket:
                # cap for safety on huge baskets
                items = items[:max_per_aisle_in_basket]

            items_sorted = sorted(items)
            for x in range(len(items_sorted)):
                ix = items_sorted[x]
                for y in range(x + 1, len(items_sorted)):
                    iy = items_sorted[y]
                    pair_count[(ix, iy)] += 1

    return item_count, pair_count


# ----------------------------
# 4) Substitute ranking within aisle using re-ranking
# ----------------------------
def get_co_count(pair_count, i: int, j: int) -> int:
    if i == j:
        return 0
    a, b = (i, j) if i < j else (j, i)
    return pair_count.get((a, b), 0)


def substitute_rank_within_aisle(
    query_pid: int,
    top_k: int,
    alpha: float,
    item_count,
    pair_count,
):
    """
    Candidates: all items in same aisle as query
    Base sim: cosine similarity in embedding space
    Penalty: alpha * co_rate, where co_rate = co / min(count(center), count(candidate))
    """
    if query_pid not in pid2idx:
        print("query not in embeddings:", query_pid)
        return

    q_idx = pid2idx[query_pid]
    q_meta = pid2meta.get(query_pid, {})
    q_aisle = q_meta.get("aisle_id")

    if q_aisle is None:
        print("no aisle meta for:", query_pid)
        return

    # Candidate indices within same aisle
    cand_idx = [i for i, a in enumerate(idx2aisle) if a == q_aisle]
    if len(cand_idx) <= 1:
        print("aisle too small for:", query_pid, "aisle_id=", q_aisle)
        return

    cand_idx_t = torch.tensor(cand_idx, dtype=torch.long)
    sims = emb_norm[cand_idx_t] @ emb_norm[q_idx]  # [C]

    # Compute substitute score = sim - alpha*co_rate
    # co_rate = co / min(count(center), count(candidate))  -> value in [0, 1]
    scores = []
    c_q = item_count.get(q_idx, 1)
    for local_pos, i in enumerate(cand_idx):
        if i == q_idx:
            continue
        co = get_co_count(pair_count, q_idx, i)
        c_i = item_count.get(i, 1)
        denom = min(c_q, c_i)
        co_rate = (co / denom) if denom > 0 else 0.0
        sim_val = float(sims[local_pos].item())
        score = sim_val - alpha * co_rate
        scores.append((score, sim_val, co, co_rate, i))

    scores.sort(key=lambda x: x[0], reverse=True)

    print("\n==============================")
    print(f"QUERY: {query_pid} | {q_meta.get('product_name')}")
    print(f"  {q_meta.get('department')} › {q_meta.get('aisle')} (aisle_id={q_aisle})")
    print("==============================")

    print("\nTop substitutes (re-ranked):")
    for score, sim, co, co_rate, i in scores[:top_k]:
        pid = idx2pid[i]
        m = pid2meta.get(pid, {})
        print(
            f"score {score: .3f} | sim {sim: .3f} | co_rate {co_rate: .3f} | co {co:4d} | "
            f"{pid:>6} | {m.get('product_name')}"
        )

    print("\nMost co-bought (within aisle, not substitutes):")
    # show items with highest co-occurrence (often complements / bundles inside aisle)
    most_cobought = sorted(scores, key=lambda x: x[2], reverse=True)[:top_k]
    for score, sim, co, co_rate, i in most_cobought:
        pid = idx2pid[i]
        m = pid2meta.get(pid, {})
        print(
            f"co {co:4d} | co_rate {co_rate: .3f} | sim {sim: .3f} | "
            f"{pid:>6} | {m.get('product_name')}"
        )


# ----------------------------
# 5) Run: build counts once, then query many times
# ----------------------------
if __name__ == "__main__":
    vocab = build_vocab_polars("data/order_products__prior.csv", min_count=50)

    # IMPORTANT: build baskets from the same file / vocab used in training ideally
    baskets = InstacartBasketsPolars(
        "data/order_products__prior.csv",
        vocab=vocab,
        batch_size=200_000,
        max_items_per_order=80,
    )

    item_count, pair_count = build_cooccurrence_within_aisle(
        baskets_ds=baskets,
        idx2aisle=idx2aisle,
        max_per_aisle_in_basket=30,
    )

    # Example queries (Instacart-known ids; replace as you like)
    # Banana = 24852, Bag of Organic Bananas = 13176
    substitute_rank_within_aisle(
        query_pid=24852,
        top_k=15,
        alpha=0.8,   # tune this
        item_count=item_count,
        pair_count=pair_count,
    )

    substitute_rank_within_aisle(
        query_pid=13176,
        top_k=15,
        alpha=0.8,
        item_count=item_count,
        pair_count=pair_count,
    )