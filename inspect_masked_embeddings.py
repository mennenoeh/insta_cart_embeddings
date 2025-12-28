

import torch
import torch.nn.functional as F
import polars as pl


def load_meta():
    products = pl.read_csv("data/products.csv")
    aisles = pl.read_csv("data/aisles.csv")
    departments = pl.read_csv("data/departments.csv")

    meta = (
        products
        .join(aisles, on="aisle_id", how="left")
        .join(departments, on="department_id", how="left")
        .select([
            "product_id",
            "product_name",
            "aisle_id",
            "aisle",
            "department_id",
            "department",
        ])
    )
    pid2meta = {r["product_id"]: r for r in meta.iter_rows(named=True)}
    return pid2meta


def pretty(pid: int, pid2meta: dict) -> str:
    m = pid2meta.get(pid)
    if m is None:
        return f"{pid} | <no meta>"
    return f"{pid} | {m.get('product_name')} ({m.get('department')} › {m.get('aisle')})"


def inspect_global(pid: int, emb_norm: torch.Tensor, idx2pid: list[int], pid2idx: dict[int, int], pid2meta: dict, top_k: int = 15):
    if pid not in pid2idx:
        print(f"product_id {pid} not in embeddings")
        return

    q = pid2idx[pid]
    v = emb_norm[q]
    sims = torch.mv(emb_norm, v)  # [V]
    order = torch.argsort(sims, descending=True)

    print("\n==============================")
    print("QUERY (GLOBAL):", pretty(pid, pid2meta))
    print("==============================")

    shown = 0
    for i in order.tolist():
        cand = idx2pid[i]
        if cand == pid:
            continue
        print(f"{float(sims[i]): .3f} | {pretty(cand, pid2meta)}")
        shown += 1
        if shown >= top_k:
            break


def inspect_within_aisle(pid: int, emb_norm: torch.Tensor, idx2pid: list[int], pid2idx: dict[int, int], pid2meta: dict, top_k: int = 15):
    if pid not in pid2idx:
        print(f"product_id {pid} not in embeddings")
        return

    m = pid2meta.get(pid)
    if m is None:
        print(f"No metadata for product_id {pid}")
        return

    aisle_id = m.get("aisle_id")
    if aisle_id is None:
        print(f"No aisle_id for product_id {pid}")
        return

    q = pid2idx[pid]
    v = emb_norm[q]

    cand_indices = []
    for i, cand_pid in enumerate(idx2pid):
        cm = pid2meta.get(cand_pid)
        if cm is None:
            continue
        if cm.get("aisle_id") == aisle_id:
            cand_indices.append(i)

    if len(cand_indices) <= 1:
        print(f"Aisle too small for product_id {pid} (aisle_id={aisle_id}, n={len(cand_indices)})")
        return

    cand_idx_t = torch.tensor(cand_indices, dtype=torch.long)
    sims = emb_norm[cand_idx_t] @ v  # [C]
    order = torch.argsort(sims, descending=True)

    print("\n==============================")
    print("QUERY (AISLE):", pretty(pid, pid2meta))
    print("==============================")

    shown = 0
    for r in order.tolist():
        i = cand_indices[r]
        cand = idx2pid[i]
        if cand == pid:
            continue
        print(f"{float(sims[r]): .3f} | {pretty(cand, pid2meta)}")
        shown += 1
        if shown >= top_k:
            break


def main():
    ckpt = torch.load("embeddings_masked.pt", map_location="cpu")
    emb = ckpt["emb"]
    idx2pid = ckpt["idx2pid"]

    emb_norm = F.normalize(emb, dim=1)
    pid2idx = {pid: i for i, pid in enumerate(idx2pid)}

    pid2meta = load_meta()

    print("Embeddings:", tuple(emb.shape))

    # Common Instacart examples
    # Banana: 24852
    # Bag of Organic Bananas: 13176
    # Organic Banana (often): 37067

    for pid in [24852, 13176, 37067]:
        inspect_global(pid, emb_norm, idx2pid, pid2idx, pid2meta, top_k=15)
        inspect_within_aisle(pid, emb_norm, idx2pid, pid2idx, pid2meta, top_k=15)


if __name__ == "__main__":
    main()