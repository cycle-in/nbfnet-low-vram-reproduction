import itertools
base = os.environ.get("FB15K237_DIR") or os.path.join(os.path.expanduser("~"), "datasets", "knowledge_graphs")
def load(name):
    with open(base + "\\" + name, encoding="utf-8") as fh:
        rows = [tuple(line.rstrip("\n").split("\t")) for line in fh if line.strip()]
    return rows
tr, va, te = load("fb15k237_train.txt"), load("fb15k237_valid.txt"), load("fb15k237_test.txt")
print(f"行数: train={len(tr)} valid={len(va)} test={len(te)}  (官方正典: 272115 / 17535 / 20466)")
print(f"格式样例: {tr[0]}  字段数: {[len(r) for r in (tr[0], va[0], te[0])]}")
S = lambda rows: set(rows)
st, sv, se = S(tr), S(va), S(te)
print(f"精确三元组相交: train∩valid={len(st & sv)}  train∩test={len(st & se)}  valid∩test={len(sv & se)}")
# 反向方向重叠（(h,r,t) vs (t,r,h)）
inv_tr = set((t, r, h) for h, r, t in tr)
inv_va = set((t, r, h) for h, r, t in va)
print(f"反向重叠: valid 的 (t,r,h) 出现在 train: {len(inv_tr & sv)} ; test 的 (t,r,h) 出现在 train: {len(inv_tr & se)} ; valid∩test 反向: {len(inv_va & se)}")
ents = set(); rels = set()
for rows in (tr, va, se):
    for h, r, t in rows: ents.add(h); ents.add(t); rels.add(r)
print(f"实体 {len(ents)}（正典 14541，含无三元组实体差 1 属正常）  关系 {len(rels)}（正典 237）")
# 重复行检查
for nm, rows in [("train", tr), ("valid", va), ("test", te)]:
    print(f"{nm} 重复行: {len(rows) - len(S(rows))}")
