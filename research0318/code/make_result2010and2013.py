# evaluate_2010_2013.py
# 2010形式（cell.n.1 / cell.n.1&&2）と 2013形式（dismiss%2:32:00::/4 ...）の両方に対応
import os
import re
import pandas as pd
import numpy as np
import itertools
from typing import List, Dict, Optional

# ==============================
# 固定パス（必要に応じてここを書き換え）
# ==============================
KEY_PATH   = "all2013.key"               # ← all2010.key / all2013.key のどちらでもOK
PRED_PATH  = "predictions_gpt4o-2013_train10.csv"  # 予測CSV（必須列: instance_id or id, predicted_sense_idx）
OUTDIR     = "results2013-train1.0"               # 出力フォルダ

os.makedirs(OUTDIR, exist_ok=True)

# ==============================
# 金ラベル（意味番号）抽出ユーティリティ
# ==============================
def extract_gold_nums_from_token(tok: str) -> List[int]:
    """
    単一トークンから金ラベル番号（int）を抽出。
    対応例：
      - 2010系: 'cell.n.1' / 'cell.n.1&&2' / 'cell.n.1,2' → [1], [1,2], [1,2]
      - 2013系: 'dismiss%2:32:00::/4' → [4]
    """
    tok = str(tok)
    if "%" in tok and "/" in tok:
        # 2013系: '.../4' の末尾数値を取得
        m = re.search(r"/(\d+)$", tok)
        return [int(m.group(1))] if m else []
    # 2010系: すべての数字を拾う（1&&2, 1,2 などもOK）
    nums = re.findall(r"\d+", tok)
    return [int(x) for x in nums] if nums else []

def extract_gold_nums_from_tokens(tokens: List[str]) -> List[int]:
    """
    金ラベル列（3トークン目以降）から、すべての意味番号を集約。
    all2013 では複数トークン（例: dismiss%.../4 dismiss%.../2 ...）、
    all2010 では単一トークンに複数（1&&2）もあり得る。
    """
    gold: List[int] = []
    for t in tokens:
        gold.extend(extract_gold_nums_from_token(t))
    # 重複排除しつつ順序は大体維持
    seen = set()
    uniq = []
    for x in gold:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq

# ==============================
# goldキー読み込み（2010/2013両対応）
# ==============================
def load_gold_key(path: str) -> pd.DataFrame:
    """
    各行（例）:
      2010:  campaign.n  campaign.n.93   campaign.n.1
      2013:  dismiss.v   dismiss.v.16    dismiss%2:32:00::/4 dismiss%2:41:01::/2 ...
    戻り: DataFrame(word, instance_id, gold_sense_nums[List[int]])
    """
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            line = ln.strip()
            if not line or line.startswith("#"):
                continue
            parts = re.split(r"\s+", line)
            if len(parts) < 3:
                continue
            word, instance_id, *sense_tokens = parts
            gold_nums = extract_gold_nums_from_tokens(sense_tokens)
            if not gold_nums:
                continue
            rows.append((word, instance_id, gold_nums))
    return pd.DataFrame(rows, columns=["word", "instance_id", "gold_sense_nums"])

# ==============================
# 予測読み込み（id or instance_id, predicted_sense_idx 必須）
# ==============================
def load_predictions(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # id → instance_id 正規化
    if "instance_id" not in df.columns and "id" in df.columns:
        df = df.rename(columns={"id": "instance_id"})
    if "instance_id" not in df.columns:
        raise ValueError("predictions CSV に instance_id (または id) 列が必要です。")

    # 予測番号
    pred_col = None
    for c in ["predicted_sense_idx", "pred_sense", "prediction", "predicted_sense"]:
        if c in df.columns:
            pred_col = c
            break
    if pred_col is None:
        raise ValueError("predictions CSV に predicted_sense_idx 列が必要です。")

    df["pred_sense_num"] = pd.to_numeric(df[pred_col], errors="coerce")
    # word 列があれば使う、無ければ instance から復元
    if "word" not in df.columns or df["word"].isna().any():
        w = df["instance_id"].astype(str).str.extract(r"^([A-Za-z\-_]+\.[nva])\.\d+")[0]
        df["word"] = df.get("word", w).fillna(w)
    return df[["word", "instance_id", "pred_sense_num"]]

# ==============================
# gold→pred の最適1対1マッピング（正答最大化）
# gold は複数可（各候補に加点）
# ==============================
def best_mapping_for_word(df_word: pd.DataFrame) -> Dict[int, Optional[int]]:
    dfw = df_word.dropna(subset=["pred_sense_num"]).copy()
    if dfw.empty:
        return {}
    dfw["pred_sense_num"] = dfw["pred_sense_num"].astype(int)

    # ラベル候補集合
    gold_set = set()
    pred_set = set(dfw["pred_sense_num"].astype(int).unique().tolist())
    for _, r in dfw.iterrows():
        gold_set |= set(int(x) for x in r["gold_sense_nums"])
    gold_labels = sorted(gold_set)
    pred_labels = sorted(pred_set)
    if not gold_labels or not pred_labels:
        return {}

    # 混同行列 counts[g][p]
    counts: Dict[int, Dict[int, int]] = {g: {p: 0 for p in pred_labels} for g in gold_labels}
    for _, r in dfw.iterrows():
        p = int(r["pred_sense_num"])
        for g in r["gold_sense_nums"]:
            g = int(g)
            if g in counts and p in counts[g]:
                counts[g][p] += 1

    G, P = len(gold_labels), len(pred_labels)
    best_map: Dict[int, Optional[int]] = {g: None for g in gold_labels}
    best_correct = -1

    # 小規模は全探索（最適）／大規模は貪欲
    if G <= 8 and P > 0:
        if P >= G:
            for cols in itertools.combinations(pred_labels, G):
                for perm in itertools.permutations(cols, G):
                    m = {g: perm[i] for i, g in enumerate(gold_labels)}
                    correct = sum(counts[g][m[g]] for g in gold_labels if m[g] is not None)
                    if correct > best_correct:
                        best_correct = correct
                        best_map = m
        else:
            for gold_subset in itertools.combinations(gold_labels, P):
                for perm in itertools.permutations(pred_labels, P):
                    m = {g: None for g in gold_labels}
                    for i, g in enumerate(gold_subset):
                        m[g] = perm[i]
                    correct = sum(counts[g][m[g]] for g in gold_labels if m[g] is not None)
                    if correct > best_correct:
                        best_correct = correct
                        best_map = m
    else:
        used = set()
        for g in gold_labels:
            best_p, best_cnt = None, -1
            for p in pred_labels:
                if p in used:
                    continue
                c = counts[g][p]
                if c > best_cnt:
                    best_cnt, best_p = c, p
            if best_p is not None:
                best_map[g] = best_p
                used.add(best_p)

    return best_map

# ==============================
# 評価（予測欠損は除外）
# ==============================
def evaluate_to_results(key_path: str, pred_path: str, outdir: str):
    gold_df = load_gold_key(key_path)
    pred_df = load_predictions(pred_path)

    merged = pd.merge(gold_df, pred_df, on=["word", "instance_id"], how="inner")
    merged = merged.dropna(subset=["pred_sense_num"]).copy()
    merged["pred_sense_num"] = merged["pred_sense_num"].astype(int)

    mapping_rows = []
    per_word_rows = []
    word_mapdict: Dict[str, Dict[int, Optional[int]]] = {}

    for word, group in merged.groupby("word"):
        m = best_mapping_for_word(group)
        word_mapdict[word] = m
        for g, p in sorted(m.items(), key=lambda x: x[0]):
            mapping_rows.append({"word": word, "gold_sense_num": g, "mapped_pred_sense_num": p})

        # 正誤（複数金ラベルのいずれかで mapped==pred を満たせば正解）
        grp = group.copy()
        def is_correct(row):
            pred_num = int(row["pred_sense_num"])
            for g in row["gold_sense_nums"]:
                mp = m.get(int(g), None)
                if mp is not None and mp == pred_num:
                    return True
            return False

        grp["correct"] = grp.apply(is_correct, axis=1)
        acc = grp["correct"].mean() if len(grp) else 0.0
        per_word_rows.append({"word": word, "n": int(grp.shape[0]), "accuracy": round(float(acc), 4)})
        merged.loc[grp.index, "correct"] = grp["correct"]

    mapping_df = pd.DataFrame(mapping_rows).sort_values(["word", "gold_sense_num"])
    acc_df = pd.DataFrame(per_word_rows).sort_values(["accuracy", "n"], ascending=[False, False])






    mapping_path = os.path.join(outdir, "best_mappings_by_word.csv")
    acc_path = os.path.join(outdir, "accuracy_by_word.csv")
    merged_path = os.path.join(outdir, "merged_with_mapping_and_correct.csv")
    report_path = os.path.join(outdir, "eval_report.csv")






    mapping_df.to_csv(mapping_path, index=False, encoding="utf-8-sig")
    acc_df.to_csv(acc_path, index=False, encoding="utf-8-sig")
    merged.to_csv(merged_path, index=False, encoding="utf-8-sig")

    overall_acc = float(merged["correct"].mean()) if len(merged) else 0.0
    pd.DataFrame([{
        "total_evaluated_rows": int(merged.shape[0]),
        "overall_accuracy": round(overall_acc, 4),
    }]).to_csv(report_path, index=False, encoding="utf-8-sig")

    print(f"[DONE] overall accuracy (optimal mapping, multi-gold aware): {overall_acc:.4f}")
    print("Saved:")
    print(" -", mapping_path)
    print(" -", acc_path)
    print(" -", merged_path)
    print(" -", report_path)

# ==============================
# 実行
# ==============================
if __name__ == "__main__":
    evaluate_to_results(KEY_PATH, PRED_PATH, OUTDIR)

