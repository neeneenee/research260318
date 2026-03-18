#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SemEval-2010 / 2013 用 WSI パイプライン統合スクリプト (Gemini Flash 版)

- year ∈ {2010, 2013}
- label ∈ {train01-1 ... train10-5}
"""

import os
import re
import csv
import time
import unicodedata
import itertools
from typing import List, Dict, Optional, Tuple

import pandas as pd
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold

# ============================
# 設定
# ============================

# モデル選択: 'gemini-1.5-flash' (高速・低コスト)
# ※Gemini 2.0 Flash Experimentalを使いたい場合は "gemini-2.0-flash-exp" に変更してください
MODEL_NAME = "gemini-2.5-flash"

BATCH_SIZE = 50  # まとめて処理する件数

# Gemini API Key (環境変数から取得することを推奨)
# export GOOGLE_API_KEY='YOUR_API_KEY'
API_KEY = os.getenv("GOOGLE_API_KEY", "")

 #まとめて回したい label 一覧
LABELS = [
    f"train{ti:02d}-{rep}"
    for ti in range(1, 11)
    for rep in range(1, 6)
]

YEARS = [2010, 2013]



# ============================
# Gemini 初期化
# ============================

def configure_gemini():
    if not API_KEY or "APIキーを入れて" in API_KEY:
        raise RuntimeError(
            "Google API Key が設定されていません。\n"
            "コード内の API_KEY 変数または環境変数 GOOGLE_API_KEY を設定してください。"
        )
    genai.configure(api_key=API_KEY)
    
    # セーフティ設定（誤検知でブロックされないように設定を緩める）
    safety_settings = {
        HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
        HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
        HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
        HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
    }
    
    model = genai.GenerativeModel(
        model_name=MODEL_NAME,
        safety_settings=safety_settings
    )
    return model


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


def gemini_define(model, cluster: Dict, sense: str) -> str:
    prompt = f"""Sense: {sense}
SVM keywords: {', '.join(cluster['svm'])}
PMI keywords: {', '.join(cluster['pmi'])}
Representative examples: {' '.join(cluster['instances'])}

Based on the keywords and examples above, generate a concise, one-sentence English definition that best describes the main meaning of this cluster.
"""
    for i in range(3):  # 最大3回リトライ
        try:
            response = model.generate_content(prompt)
            definition = response.text.strip().replace("\n", " ")
            return definition
        except Exception as e:
            # Flashは高速なのでリトライ間隔を短く設定
            wait_time = 2 * (i + 1)
            print(f"[WARN] API Error in gemini_define: {e}, retrying in {wait_time}s...")
            time.sleep(wait_time)
    return "Definition generation failed"


def make_definitions_tsv(
    model,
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
            definition = gemini_define(model, cluster, sense_name)
            print(f"      → {definition}")
            definitions.append(definition)
            # Flash モデルはレート制限が高いのでsleepは短くて良い（または不要）
            time.sleep(0.5) 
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
# (C) Gemini で語義分類
# ============================

def read_senses_from_tsv(path: str) -> Dict[str, List[str]]:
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


def classify_with_gemini(
    model,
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
            f"You are a helpful assistant classifying example sentences for the lemma '{lemma_pos}'.\n"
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
                "\nDo not include IDs or explanations in the output, just the numbers."
            )

            # API 呼び出し（失敗時リトライ）
            content = ""
            for trial in range(3):
                try:
                    # Gemini 呼び出し
                    resp = model.generate_content(
                        batch_prompt,
                        generation_config=genai.types.GenerationConfig(
                            temperature=0.0  # 分類タスクなので決定論的にする
                        )
                    )
                    content = resp.text
                    break
                except Exception as e:
                    # Flash向けに待機時間を短縮
                    wait_time = 3 * (trial + 1)
                    print(f"[WARN] classify_with_gemini error: {e}, retry {trial+1}/3 in {wait_time}s...")
                    time.sleep(wait_time)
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

            # 結果のパース
            numbers = re.findall(r"\d+", content)
            
            # バッチサイズと応答数が合わない場合の安全策
            if len(numbers) != len(batch):
                print(f"[WARN] Mismatch count: expected {len(batch)}, got {len(numbers)}. Content snippet: {content[:50]}...")
            
            for idx, r in enumerate(batch.itertuples(), 0):
                sense_idx = int(numbers[idx]) if idx < len(numbers) else None
                # インデックス範囲チェック
                if sense_idx and not (1 <= sense_idx <= len(senses)):
                    sense_idx = None

                results.append({
                    "id": r.id,
                    "lemma_pos": r.lemma_pos,
                    "text": r.text,
                    "predicted_sense_idx": sense_idx,
                    "predicted_sense_text": (
                        senses[sense_idx - 1] if sense_idx else None
                    ),
                })
            
            # Flashモデルは高速なので待機時間を短縮（1秒程度）
            time.sleep(1)

    return pd.DataFrame(results)


def run_classification(
    model,
    defs_path: str,
    examples_tsv: str,
    out_csv: str
) -> None:
    print(f"[STEP 3] Gemini (Flash) による語義分類: {examples_tsv} -> {out_csv}")
    senses = read_senses_from_tsv(defs_path)
    examples = load_examples_tsv(examples_tsv)
    out_df = classify_with_gemini(model, senses, examples)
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
    model
) -> float:
    """
    year ∈ {2010, 2013}, label 例: 'train09-5'
    """
    ystr = str(year)

    # パス設定
    RESULT_INST_PATH = f"result_inst{ystr}-{label}.txt"
    HELDOUT_TXT_PATH = f"heldout_instances-SemEval{ystr}_{label}.txt"
    HELDOUT_TSV_PATH = f"heldout_instances-SemEval_flash-{ystr}_{label}.tsv"
    DEFS_TSV_PATH = f"all_senses_definitions_flash-{ystr}_{label}.tsv"
    PRED_PATH = f"predictions_flash-{ystr}_{label}.csv"
    GOLD_KEY_PATH = f"all{ystr}.key"
    OUTDIR = f"results_flash-{ystr}-{label}"

    print("\n" + "=" * 60)
    print(f"  YEAR {year} / LABEL {label}")
    print("=" * 60)

    # STEP1: 定義生成
    if not os.path.exists(DEFS_TSV_PATH):
        try:
            make_definitions_tsv(model, RESULT_INST_PATH, DEFS_TSV_PATH)
        except FileNotFoundError:
            print(f"[SKIP] {RESULT_INST_PATH} が見つかりません。スキップします。")
            return 0.0
    else:
        print(f"[SKIP] {DEFS_TSV_PATH} は既に存在するため作成をスキップします。")

    # STEP2: Heldout前処理
    if not os.path.exists(HELDOUT_TSV_PATH):
        try:
            make_heldout_tsv(HELDOUT_TXT_PATH, HELDOUT_TSV_PATH)
        except FileNotFoundError:
            print(f"[SKIP] {HELDOUT_TXT_PATH} が見つかりません。スキップします。")
            return 0.0
    
    # STEP3: Gemini分類
    if not os.path.exists(PRED_PATH):
        run_classification(model, DEFS_TSV_PATH, HELDOUT_TSV_PATH, PRED_PATH)
    else:
        print(f"[SKIP] {PRED_PATH} は既に存在するため分類をスキップします。")

    # STEP4: 評価
    if os.path.exists(GOLD_KEY_PATH):
        acc = evaluate_to_results(GOLD_KEY_PATH, PRED_PATH, OUTDIR)
    else:
        print(f"[WARN] Gold Key ({GOLD_KEY_PATH}) がないため評価できません。")
        acc = 0.0

    print(f"\nSUMMARY {year}-{label}: {acc*100:.2f}%\n")
    return acc


# ============================
# メイン
# ============================

def main():
    try:
        model = configure_gemini()
    except Exception as e:
        print(f"初期化エラー: {e}")
        return

    summary: List[Tuple[int, str, Optional[float]]] = []

    for year in YEARS:
        for label in LABELS:

            if year == 2010:
                # 2010年は train10-1 から train10-5 のみ実行
                if not label.startswith("train10-"):
                    continue
            # 2013年は LABELS の全範囲（train01-1からtrain10-5）を実

            try:
                acc = run_for_year_and_label(year, label, model)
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