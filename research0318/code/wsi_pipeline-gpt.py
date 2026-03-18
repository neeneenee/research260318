#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SemEval-2013 用 WSI パイプライン統合スクリプト

1. クラスタ結果(result_inst2013-train10.txt) -> 語義定義TSV
2. heldoutインスタンスTXT -> TSV
3. GPTで語義分類 -> predictions CSV
4. gold key と突き合わせて評価 -> results ディレクトリ
"""

import os
import re
import csv
import time
import unicodedata
import itertools
from typing import List, Dict, Optional

import pandas as pd
from openai import OpenAI
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SemEval-2010 / 2013 用 WSI パイプライン統合スクリプト

- year ∈ {2010, 2013}
- label ∈ {
    train01-1 ... train01-5,
    ...
    train09-1 ... train09-5
  }

各 (year, label) について以下を実行:

1. クラスタ結果(result_inst{year}-{label}.txt) -> 語義定義TSV
   all_senses_definitions{year}_{label}.tsv

2. heldout TXT -> TSV
   heldout_instances-SemEval{year}_{label}.txt
   -> heldout_instances-SemEval{year}_{label}.tsv

3. GPT で語義分類
   -> predictions_gpt4o-{year}_{label}.csv

4. gold key (all{year}.key) と突き合わせて評価
   -> results{year}-{label}/ 以下に CSV とレポートを書き出す

最後に、各 (year, label) ごとの accuracy を
  {year}-{label}: xx.xx%
という形式で表示する。
"""

import os
import re
import csv
import time
import unicodedata
import itertools
from typing import List, Dict, Optional, Tuple

import pandas as pd
from openai import OpenAI

# ============================
# 設定
# ============================

MODEL_NAME = "gpt-4o"
#MODEL_NAME = "gpt-5"
BATCH_SIZE = 50  # GPT に投げるときのバッチサイズ

# まとめて回したい label 一覧
LABELS = [
    f"train{ti:02d}-{rep}"
    for ti in range(1, 11)
    for rep in range(1, 6)
]
YEARS = [2010, 2013]
"""
LABELS = [
    "train09-3", "train09-4", "train09-5",
    "train10-1", "train10-2", "train10-3", "train10-4", "train10-5"
]

YEARS = [2010]

LABELS = [
    "train03-3",
    "train03-4",
    "train03-5",
    "train04-1",
    "train04-2",
    "train04-3",
    "train04-4",
    "train04-5",
    "train05-1",
    "train05-2",
    "train05-3",
    "train05-4",
    "train05-5",
    "train06-1",
    "train06-2",
    "train06-3",
    "train06-4",
    "train06-5",
    "train07-1",
    "train07-2",
    "train07-3",
]
"""


# ============================
# OpenAI クライアント
# ============================

def get_client() -> OpenAI:
    api_key = ""
    if not api_key:
        raise RuntimeError(
            "環境変数 OPENAI_API_KEY が設定されていません。\n"
            "例: export OPENAI_API_KEY='YOUR-API-KEY'"
        )
    return OpenAI(api_key=api_key)


# ============================
# (A) クラスタ結果 -> 語義定義TSV
# ============================

def split_senses(text: str):
    blocks = re.split(r'={3,}\s*クラスタごとの特徴と代表インスタンス\s*={3,}', text)
    sense_blocks = []
    for block in blocks:
        m = re.search(r'(\w+\.\w+)', block)
        if m:
            sense_name = m.group(1)
            sense_blocks.append((sense_name, block))
    return sense_blocks


def extract_clusters(block: str):
    pattern = (
        r'クラスタ\s*\d+.*?\n'
        r'\s*特徴語 \(SVM\): \[(.*?)\]\n'
        r'\s*特徴語 \(PMI\): \[(.*?)\]\n'
        r'\s*代表インスタンス:\s*((?:\s+- .*?\n)+)'
    )
    clusters = []
    for match in re.finditer(pattern, block):
        svm = [w.strip("' ") for w in match.group(1).split(',')]
        pmi = [w.strip("' ") for w in match.group(2).split(',')]
        instances = re.findall(r'- [\w\.]+\d*\n\s+- (.*?)(?=\n|$)', match.group(3))
        clusters.append({
            "svm": svm,
            "pmi": pmi,
            "instances": instances,
        })
    return clusters


def gpt_define(client: OpenAI, cluster: Dict, sense: str) -> str:
    prompt = f"""Sense: {sense}
SVM keywords: {', '.join(cluster['svm'])}
PMI keywords: {', '.join(cluster['pmi'])}
Representative examples: {' '.join(cluster['instances'])}
Generate a concise, one-sentence English definition that best describes the main meaning of this cluster.
"""
    for _ in range(3):  # 最大3回リトライ
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
            )
            definition = resp.choices[0].message.content.strip().replace("\n", " ")
            return definition
        except Exception as e:
            print(f"[WARN] API Error in gpt_define: {e}, retrying in 5s...")
            time.sleep(5)
    return "Definition generation failed"


def make_definitions_tsv(
    client: OpenAI,
    input_file: str,
    output_file: str
) -> None:
    print(f"[STEP 1] クラスタ結果から語義定義TSV生成: {input_file} -> {output_file}")
    if not os.path.exists(input_file):
        raise FileNotFoundError(input_file)

    with open(input_file, encoding="utf-8") as f:
        text = f.read()

    sense_blocks = split_senses(text)
    all_rows = []
    for sense_name, block in sense_blocks:
        print(f"  Sense: {sense_name}")
        clusters = extract_clusters(block)
        definitions = []
        for i, cluster in enumerate(clusters):
            print(f"    Cluster {i+1}/{len(clusters)} ...")
            definition = gpt_define(client, cluster, sense_name)
            print(f"      → {definition}")
            definitions.append(definition)
        row = [sense_name, "Definition sentences"] + definitions
        all_rows.append(row)

    if not all_rows:
        print("  ※クラスタが見つかりませんでした。空のTSVを書き出します。")

    max_clusters = max((len(row) - 2 for row in all_rows), default=0)
    for row in all_rows:
        while len(row) - 2 < max_clusters:
            row.append("")

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        for row in all_rows:
            writer.writerow(row)
    print(f"[DONE] 語義定義を書き出し: {output_file}")


# ============================
# (B) heldout TXT -> TSV
# ============================

def make_heldout_tsv(input_path: str, output_path: str) -> None:
    print(f"[STEP 2] heldout TXT -> TSV 変換: {input_path} -> {output_path}")
    if not os.path.exists(input_path):
        raise FileNotFoundError(input_path)

    rows = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = re.split(r"\s+", line, maxsplit=1)
            if len(parts) == 1:
                ex_id, text = parts[0], ""
            else:
                ex_id, text = parts[0], parts[1]
            rows.append([ex_id, text])

    with open(output_path, "w", newline="", encoding="utf-8-sig") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["id", "text"])
        writer.writerows(rows)

    print(f"[DONE] {output_path} に {len(rows)} 行を書き込みました。")


# ============================
# (C) GPT で語義分類
# ============================

def normalize(text: str) -> str:
    if pd.isna(text):
        return ""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def read_senses_from_tsv(path: str) -> Dict[str, List[str]]:
    """
    語義定義TSVから lemma_pos ごとの語義リストを読み込む。
    1列目: lemma_pos
    3列目以降: 定義文（空でないもの）
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path, sep="\t", header=None)
    senses_by_lemma: Dict[str, List[str]] = {}
    for _, row in df.iterrows():
        lemma_pos = str(row.iloc[0]).strip()
        if lemma_pos and lemma_pos.lower() != "nan":
            senses = [
                str(v).strip()
                for v in row.iloc[2:].tolist()
                if isinstance(v, str) and v.strip()
            ]
            if senses:
                senses_by_lemma[lemma_pos] = senses
    return senses_by_lemma


def load_examples_tsv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    m = df["id"].str.extract(r"^(?P<lemma>[A-Za-z\-_]+)\.(?P<pos>[nva])\.\d+")
    df["lemma_pos"] = (m["lemma"] + "." + m["pos"]).fillna("")
    return df


def classify_with_gpt(
    client: OpenAI,
    senses_by_lemma: Dict[str, List[str]],
    examples_df: pd.DataFrame
) -> pd.DataFrame:
    results = []
    for lemma_pos, group in examples_df.groupby("lemma_pos"):
        senses = senses_by_lemma.get(lemma_pos)
        if not senses:
            # 語義が見つからない場合は None で埋める
            for _, r in group.iterrows():
                results.append({
                    "id": r["id"],
                    "lemma_pos": lemma_pos,
                    "text": r["text"],
                    "predicted_sense_idx": None,
                    "predicted_sense_text": None,
                })
            continue

        prompt_base = (
            f"You are classifying example sentences for the lemma '{lemma_pos}'.\n"
            "Here are the possible senses:\n"
        )
        for i, s in enumerate(senses, 1):
            prompt_base += f"{i}. {s}\n"
        prompt_base += (
            "For each example, respond ONLY with the number of the most appropriate sense.\n"
        )

        for i in range(0, len(group), BATCH_SIZE):
            batch = group.iloc[i: i + BATCH_SIZE]
            batch_prompt = prompt_base + "\nExamples:\n"
            for _, r in batch.iterrows():
                batch_prompt += f"ID: {r['id']}\nSentence: {r['text']}\n"
            batch_prompt += (
                "\nAnswer format: one number per line in the same order as the examples."
            )

            # API 呼び出し（失敗時リトライ）
            for trial in range(3):
                try:
                    resp = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=[{"role": "user", "content": batch_prompt}],
                        temperature=1,
                    )
                    content = resp.choices[0].message.content
                    break
                except Exception as e:
                    print(f"[WARN] classify_with_gpt error: {e}, retry {trial+1}/3 ...")
                    time.sleep(5)
            else:
                # 3回失敗した場合は全部 None
                for r in batch.itertuples():
                    results.append({
                        "id": r.id,
                        "lemma_pos": r.lemma_pos,
                        "text": r.text,
                        "predicted_sense_idx": None,
                        "predicted_sense_text": None,
                    })
                continue

            numbers = re.findall(r"\d+", content)
            for idx, r in enumerate(batch.itertuples(), 0):
                sense_idx = int(numbers[idx]) if idx < len(numbers) else None
                results.append({
                    "id": r.id,
                    "lemma_pos": r.lemma_pos,
                    "text": r.text,
                    "predicted_sense_idx": sense_idx,
                    "predicted_sense_text": (
                        senses[sense_idx - 1]
                        if sense_idx and 1 <= sense_idx <= len(senses)
                        else None
                    ),
                })
    return pd.DataFrame(results)


def run_classification(
    client: OpenAI,
    defs_path: str,
    examples_tsv: str,
    out_csv: str
) -> None:
    print(f"[STEP 3] GPT による語義分類: {examples_tsv} -> {out_csv}")
    senses = read_senses_from_tsv(defs_path)
    examples = load_examples_tsv(examples_tsv)
    out_df = classify_with_gpt(client, senses, examples)
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[DONE] 分類結果を書き出し: {out_csv}")


# ============================
# (D) 評価ロジック
# ============================

def extract_gold_nums_from_token(tok: str) -> List[int]:
    tok = str(tok)
    if "%" in tok and "/" in tok:
        m = re.search(r"/(\d+)$", tok)
        return [int(m.group(1))] if m else []
    nums = re.findall(r"\d+", tok)
    return [int(x) for x in nums] if nums else []


def extract_gold_nums_from_tokens(tokens: List[str]) -> List[int]:
    gold: List[int] = []
    for t in tokens:
        gold.extend(extract_gold_nums_from_token(t))
    seen = set()
    uniq = []
    for x in gold:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


def load_gold_key(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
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


def load_predictions(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)

    if "instance_id" not in df.columns and "id" in df.columns:
        df = df.rename(columns={"id": "instance_id"})
    if "instance_id" not in df.columns:
        raise ValueError("predictions CSV に instance_id (または id) 列が必要です。")

    pred_col = None
    for c in ["predicted_sense_idx", "pred_sense", "prediction", "predicted_sense"]:
        if c in df.columns:
            pred_col = c
            break
    if pred_col is None:
        raise ValueError("predictions CSV に predicted_sense_idx 列が必要です。")

    df["pred_sense_num"] = pd.to_numeric(df[pred_col], errors="coerce")
    if "word" not in df.columns or df["word"].isna().any():
        w = df["instance_id"].astype(str).str.extract(r"^([A-Za-z\-_]+\.[nva])\.\d+")[0]
        df["word"] = df.get("word", w).fillna(w)
    return df[["word", "instance_id", "pred_sense_num"]]


def best_mapping_for_word(df_word: pd.DataFrame) -> Dict[int, Optional[int]]:
    dfw = df_word.dropna(subset=["pred_sense_num"]).copy()
    if dfw.empty:
        return {}
    dfw["pred_sense_num"] = dfw["pred_sense_num"].astype(int)

    gold_set = set()
    pred_set = set(dfw["pred_sense_num"].astype(int).unique().tolist())
    for _, r in dfw.iterrows():
        gold_set |= set(int(x) for x in r["gold_sense_nums"])
    gold_labels = sorted(gold_set)
    pred_labels = sorted(pred_set)
    if not gold_labels or not pred_labels:
        return {}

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


def evaluate_to_results(
    key_path: str,
    pred_path: str,
    outdir: str
) -> float:
    print(f"[STEP 4] 評価: key={key_path}, pred={pred_path}, outdir={outdir}")
    os.makedirs(outdir, exist_ok=True)

    gold_df = load_gold_key(key_path)
    pred_df = load_predictions(pred_path)

    merged = pd.merge(gold_df, pred_df, on=["word", "instance_id"], how="inner")
    merged = merged.dropna(subset=["pred_sense_num"]).copy()
    merged["pred_sense_num"] = merged["pred_sense_num"].astype(int)

    mapping_rows = []
    per_word_rows = []

    for word, group in merged.groupby("word"):
        m = best_mapping_for_word(group)
        for g, p in sorted(m.items(), key=lambda x: x[0]):
            mapping_rows.append({
                "word": word,
                "gold_sense_num": g,
                "mapped_pred_sense_num": p,
            })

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
        per_word_rows.append({
            "word": word,
            "n": int(grp.shape[0]),
            "accuracy": round(float(acc), 4),
        })
        merged.loc[grp.index, "correct"] = grp["correct"]

    mapping_df = pd.DataFrame(mapping_rows).sort_values(["word", "gold_sense_num"])
    acc_df = pd.DataFrame(per_word_rows).sort_values(
        ["accuracy", "n"], ascending=[False, False]
    )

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

    print(f"[DONE] overall accuracy: {overall_acc:.4f}")
    print("  Saved:")
    print("   -", mapping_path)
    print("   -", acc_path)
    print("   -", merged_path)
    print("   -", report_path)

    return overall_acc


# ============================
# (E) year, label ごとの実行ラッパー
# ============================

def run_for_year_and_label(
    year: int,
    label: str,
    client: OpenAI
) -> float:
    """
    year ∈ {2010, 2013}, label 例: 'train09-5'
    1〜4のステップをまとめて実行し、overall accuracy を返す。
    """
    ystr = str(year)

    # パスを year と label から自動生成
    RESULT_INST_PATH = f"result_inst{ystr}-{label}.txt"
    HELDOUT_TXT_PATH = f"heldout_instances-SemEval{ystr}_{label}.txt"
    HELDOUT_TSV_PATH = f"heldout_instances-SemEval_gpt5-{ystr}_{label}.tsv"
    DEFS_TSV_PATH = f"all_senses_definitions_gpt5-{ystr}_{label}.tsv"
    PRED_PATH = f"predictions_gpt5-{ystr}_{label}.csv"
    #PRED_PATH = f"predictions_gpt4o-{ystr}_{label}.csv"
    GOLD_KEY_PATH = f"all{ystr}.key"
    OUTDIR = f"results_gpt5-{ystr}-{label}"

    print("\n" + "=" * 60)
    print(f"  YEAR {year} / LABEL {label}")
    print("=" * 60)

    # STEP1
    make_definitions_tsv(client, RESULT_INST_PATH, DEFS_TSV_PATH)

    # STEP2
    make_heldout_tsv(HELDOUT_TXT_PATH, HELDOUT_TSV_PATH)

    # STEP3
    run_classification(client, DEFS_TSV_PATH, HELDOUT_TSV_PATH, PRED_PATH)

    # STEP4
    acc = evaluate_to_results(GOLD_KEY_PATH, PRED_PATH, OUTDIR)

    # 要求どおり "[label] --%" っぽく表示
    print(f"\nSUMMARY {year}-{label}: {acc*100:.2f}%\n")
    return acc


# ============================
# メイン
# ============================

def main():
    client = get_client()

    summary: List[Tuple[int, str, Optional[float]]] = []

    for year in YEARS:
        for label in LABELS:
            try:
                acc = run_for_year_and_label(year, label, client)
            except Exception as e:
                print(f"[ERROR] year={year}, label={label}: {e}")
                acc = None
            summary.append((year, label, acc))

    print("\n" + "#" * 60)
    print("  ALL RESULTS SUMMARY")
    print("#" * 60)
    for year, label, acc in summary:
        if acc is None:
            print(f"{year}-{label}: ERROR")
        else:
            print(f"{year}-{label}: {acc*100:.2f}%")
    print("#" * 60 + "\n")


if __name__ == "__main__":
    main()


# ============================
# パス設定（必要に応じて書き換え）
# ============================
"""
RESULT_INST_PATH = "result_inst2013-train10.txt"
HELDOUT_TXT_PATH = "heldout_instances-SemEval2013_train10.txt"
HELDOUT_TSV_PATH = "heldout_instances-SemEval2013_train10.tsv"
DEFS_TSV_PATH = "all_senses_definitions2013_train10.tsv"
PRED_PATH = "predictions_gpt4o-2013_train10.csv"
GOLD_KEY_PATH = "all2013.key"
OUTDIR = "results2013-train1.0"

MODEL_NAME = "gpt-4o"
BATCH_SIZE = 50
"""


# ============================
# (A) クラスタ結果 -> 語義定義TSV
#   （make_prediction.py を統合）
# ============================
def split_senses(text: str):
    blocks = re.split(r'={3,}\s*クラスタごとの特徴と代表インスタンス\s*={3,}', text)
    sense_blocks = []
    for block in blocks:
        m = re.search(r'(\w+\.\w+)', block)
        if m:
            sense_name = m.group(1)
            sense_blocks.append((sense_name, block))
    return sense_blocks

def extract_clusters(block: str):
    pattern = (
        r'クラスタ\s*\d+.*?\n'
        r'\s*特徴語 \(SVM\): \[(.*?)\]\n'
        r'\s*特徴語 \(PMI\): \[(.*?)\]\n'
        r'\s*代表インスタンス:\s*((?:\s+- .*?\n)+)'
    )
    clusters = []
    for match in re.finditer(pattern, block):
        svm = [w.strip("' ") for w in match.group(1).split(',')]
        pmi = [w.strip("' ") for w in match.group(2).split(',')]
        instances = re.findall(r'- [\w\.]+\d*\n\s+- (.*?)(?=\n|$)', match.group(3))
        clusters.append({
            "svm": svm,
            "pmi": pmi,
            "instances": instances,
        })
    return clusters

def gpt_define(client: OpenAI, cluster: Dict, sense: str) -> str:
    prompt = f"""Sense: {sense}
SVM keywords: {', '.join(cluster['svm'])}
PMI keywords: {', '.join(cluster['pmi'])}
Representative examples: {' '.join(cluster['instances'])}
Generate a concise, one-sentence English definition that best describes the main meaning of this cluster.
"""
    for _ in range(3):  # 最大3回リトライ
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
            )
            definition = resp.choices[0].message.content.strip().replace("\n", " ")
            return definition
        except Exception as e:
            print(f"[WARN] API Error in gpt_define: {e}, retrying in 5s...")
            time.sleep(5)
    return "Definition generation failed"

def make_definitions_tsv(client: OpenAI,
                         input_file: str,
                         output_file: str) -> None:
    print(f"[STEP 1] クラスタ結果から語義定義TSV生成: {input_file} -> {output_file}")
    with open(input_file, encoding="utf-8") as f:
        text = f.read()

    sense_blocks = split_senses(text)
    all_rows = []
    for sense_name, block in sense_blocks:
        print(f"  Sense: {sense_name}")
        clusters = extract_clusters(block)
        definitions = []
        for i, cluster in enumerate(clusters):
            print(f"    Cluster {i+1}/{len(clusters)} ...")
            definition = gpt_define(client, cluster, sense_name)
            print(f"      → {definition}")
            definitions.append(definition)
        row = [sense_name, "Definition sentences"] + definitions
        all_rows.append(row)

    if not all_rows:
        print("  ※クラスタが見つかりませんでした。")
        return

    max_clusters = max(len(row) - 2 for row in all_rows)
    for row in all_rows:
        while len(row) - 2 < max_clusters:
            row.append("")

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        for row in all_rows:
            writer.writerow(row)
    print(f"[DONE] 語義定義を書き出し: {output_file}")

# ============================
# (B) heldout TXT -> TSV
#   （bunrui-sitasyori.py を統合）
# ============================
def make_heldout_tsv(input_path: str, output_path: str) -> None:
    print(f"[STEP 2] heldout TXT -> TSV 変換: {input_path} -> {output_path}")
    rows = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = re.split(r"\s+", line, maxsplit=1)
            if len(parts) == 1:
                ex_id, text = parts[0], ""
            else:
                ex_id, text = parts[0], parts[1]
            rows.append([ex_id, text])

    with open(output_path, "w", newline="", encoding="utf-8-sig") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["id", "text"])
        writer.writerows(rows)

    print(f"[DONE] {output_path} に {len(rows)} 行を書き込みました。")

# ============================
# (C) GPT で語義分類
#   （bunrui0813.py を統合・簡略化）
# ============================
def normalize(text: str) -> str:
    if pd.isna(text):
        return ""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def read_senses_from_tsv(path: str) -> Dict[str, List[str]]:
    """
    語義定義TSVから lemma_pos ごとの語義リストを読み込む。
    1列目: lemma_pos
    3列目以降: 定義文（空でないもの）
    """
    df = pd.read_csv(path, sep="\t", header=None)
    senses_by_lemma: Dict[str, List[str]] = {}
    for _, row in df.iterrows():
        lemma_pos = str(row.iloc[0]).strip()
        if lemma_pos and lemma_pos.lower() != "nan":
            senses = [
                str(v).strip()
                for v in row.iloc[2:].tolist()
                if isinstance(v, str) and v.strip()
            ]
            if senses:
                senses_by_lemma[lemma_pos] = senses
    return senses_by_lemma

def load_examples_tsv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    m = df["id"].str.extract(r"^(?P<lemma>[A-Za-z\-_]+)\.(?P<pos>[nva])\.\d+")
    df["lemma_pos"] = (m["lemma"] + "." + m["pos"]).fillna("")
    return df

def classify_with_gpt(client: OpenAI,
                      senses_by_lemma: Dict[str, List[str]],
                      examples_df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for lemma_pos, group in examples_df.groupby("lemma_pos"):
        senses = senses_by_lemma.get(lemma_pos)
        if not senses:
            # 語義が見つからない場合は None で埋める
            for _, r in group.iterrows():
                results.append({
                    "id": r["id"],
                    "lemma_pos": lemma_pos,
                    "text": r["text"],
                    "predicted_sense_idx": None,
                    "predicted_sense_text": None,
                })
            continue

        prompt_base = (
            f"You are classifying example sentences for the lemma '{lemma_pos}'.\n"
            "Here are the possible senses:\n"
        )
        for i, s in enumerate(senses, 1):
            prompt_base += f"{i}. {s}\n"
        prompt_base += (
            "For each example, respond ONLY with the number of the most appropriate sense.\n"
        )

        for i in range(0, len(group), BATCH_SIZE):
            batch = group.iloc[i : i + BATCH_SIZE]
            batch_prompt = prompt_base + "\nExamples:\n"
            for _, r in batch.iterrows():
                batch_prompt += f"ID: {r['id']}\nSentence: {r['text']}\n"
            batch_prompt += (
                "\nAnswer format: one number per line in the same order as the examples."
            )

            # API 呼び出し（失敗時リトライ）
            for trial in range(3):
                try:
                    resp = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=[{"role": "user", "content": batch_prompt}],
                        temperature=1,
                    )
                    content = resp.choices[0].message.content
                    break
                except Exception as e:
                    print(f"[WARN] classify_with_gpt error: {e}, retry {trial+1}/3 ...")
                    time.sleep(5)
            else:
                # 3回失敗した場合は全部 None
                for r in batch.itertuples():
                    results.append({
                        "id": r.id,
                        "lemma_pos": r.lemma_pos,
                        "text": r.text,
                        "predicted_sense_idx": None,
                        "predicted_sense_text": None,
                    })
                continue

            numbers = re.findall(r"\d+", content)
            for idx, r in enumerate(batch.itertuples(), 0):
                sense_idx = int(numbers[idx]) if idx < len(numbers) else None
                results.append({
                    "id": r.id,
                    "lemma_pos": r.lemma_pos,
                    "text": r.text,
                    "predicted_sense_idx": sense_idx,
                    "predicted_sense_text": (
                        senses[sense_idx - 1]
                        if sense_idx and 1 <= sense_idx <= len(senses)
                        else None
                    ),
                })
    return pd.DataFrame(results)

def run_classification(client: OpenAI,
                       defs_path: str,
                       examples_tsv: str,
                       out_csv: str) -> None:
    print(f"[STEP 3] GPT による語義分類: {examples_tsv} -> {out_csv}")
    senses = read_senses_from_tsv(defs_path)
    examples = load_examples_tsv(examples_tsv)
    out_df = classify_with_gpt(client, senses, examples)
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[DONE] 分類結果を書き出し: {out_csv}")

# ============================
# (D) 評価ロジック
#   （evaluate_2010_2013.py を統合）
# ============================
def extract_gold_nums_from_token(tok: str) -> List[int]:
    tok = str(tok)
    if "%" in tok and "/" in tok:
        m = re.search(r"/(\d+)$", tok)
        return [int(m.group(1))] if m else []
    nums = re.findall(r"\d+", tok)
    return [int(x) for x in nums] if nums else []

def extract_gold_nums_from_tokens(tokens: List[str]) -> List[int]:
    gold: List[int] = []
    for t in tokens:
        gold.extend(extract_gold_nums_from_token(t))
    seen = set()
    uniq = []
    for x in gold:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq

def load_gold_key(path: str) -> pd.DataFrame:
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

def load_predictions(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    if "instance_id" not in df.columns and "id" in df.columns:
        df = df.rename(columns={"id": "instance_id"})
    if "instance_id" not in df.columns:
        raise ValueError("predictions CSV に instance_id (または id) 列が必要です。")

    pred_col = None
    for c in ["predicted_sense_idx", "pred_sense", "prediction", "predicted_sense"]:
        if c in df.columns:
            pred_col = c
            break
    if pred_col is None:
        raise ValueError("predictions CSV に predicted_sense_idx 列が必要です。")

    df["pred_sense_num"] = pd.to_numeric(df[pred_col], errors="coerce")
    if "word" not in df.columns or df["word"].isna().any():
        w = df["instance_id"].astype(str).str.extract(r"^([A-Za-z\-_]+\.[nva])\.\d+")[0]
        df["word"] = df.get("word", w).fillna(w)
    return df[["word", "instance_id", "pred_sense_num"]]

def best_mapping_for_word(df_word: pd.DataFrame) -> Dict[int, Optional[int]]:
    dfw = df_word.dropna(subset=["pred_sense_num"]).copy()
    if dfw.empty:
        return {}
    dfw["pred_sense_num"] = dfw["pred_sense_num"].astype(int)

    gold_set = set()
    pred_set = set(dfw["pred_sense_num"].astype(int).unique().tolist())
    for _, r in dfw.iterrows():
        gold_set |= set(int(x) for x in r["gold_sense_nums"])
    gold_labels = sorted(gold_set)
    pred_labels = sorted(pred_set)
    if not gold_labels or not pred_labels:
        return {}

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

def evaluate_to_results(key_path: str, pred_path: str, outdir: str) -> None:
    print(f"[STEP 4] 評価: key={key_path}, pred={pred_path}, outdir={outdir}")
    os.makedirs(outdir, exist_ok=True)

    gold_df = load_gold_key(key_path)
    pred_df = load_predictions(pred_path)

    merged = pd.merge(gold_df, pred_df, on=["word", "instance_id"], how="inner")
    merged = merged.dropna(subset=["pred_sense_num"]).copy()
    merged["pred_sense_num"] = merged["pred_sense_num"].astype(int)

    mapping_rows = []
    per_word_rows = []

    for word, group in merged.groupby("word"):
        m = best_mapping_for_word(group)
        for g, p in sorted(m.items(), key=lambda x: x[0]):
            mapping_rows.append({
                "word": word,
                "gold_sense_num": g,
                "mapped_pred_sense_num": p,
            })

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
        per_word_rows.append({
            "word": word,
            "n": int(grp.shape[0]),
            "accuracy": round(float(acc), 4),
        })
        merged.loc[grp.index, "correct"] = grp["correct"]

    mapping_df = pd.DataFrame(mapping_rows).sort_values(["word", "gold_sense_num"])
    acc_df = pd.DataFrame(per_word_rows).sort_values(
        ["accuracy", "n"], ascending=[False, False]
    )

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

    print(f"[DONE] overall accuracy: {overall_acc:.4f}")
    print("  Saved:")
    print("   -", mapping_path)
    print("   -", acc_path)
    print("   -", merged_path)
    print("   -", report_path)

# ============================
# メインパイプライン
# ============================
"""
def main():
    client = get_client()

    # STEP1: クラスタ結果 -> 定義TSV
    make_definitions_tsv(client, RESULT_INST_PATH, DEFS_TSV_PATH)

    # STEP2: heldout TXT -> TSV
    make_heldout_tsv(HELDOUT_TXT_PATH, HELDOUT_TSV_PATH)

    # STEP3: GPT で分類
    run_classification(client, DEFS_TSV_PATH, HELDOUT_TSV_PATH, PRED_PATH)

    # STEP4: 評価
    evaluate_to_results(GOLD_KEY_PATH, PRED_PATH, OUTDIR)

if __name__ == "__main__":
    main()

"""