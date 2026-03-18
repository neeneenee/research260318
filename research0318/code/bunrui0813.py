#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, time, csv, math, json, random, unicodedata
import pandas as pd
from typing import List, Dict
from openai import OpenAI
from openai import NotFoundError, RateLimitError, APIStatusError


# ===== 固定パラメータ =====
OPENAI_API_KEY = ""  #
DEFS_PATH = "all_senses_definitions2013_train10.tsv"
EXAMPLES_PATH = "heldout_instances-SemEval2013_train10.tsv"
OUT_PATH = "predictions_gpt4o-2013_train10.csv"
MODEL_NAME = "gpt-4o"  # ← gpt-4o 固定
BATCH_SIZE = 50

# APIクライアント
client = OpenAI(api_key=OPENAI_API_KEY)

def normalize(text):
    """テキスト正規化（必要なら使用）"""
    if pd.isna(text):
        return ""
    t = unicodedata.normalize('NFKC', str(text)).lower()
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def read_senses_from_excel(path):
    """Excelから語義リストを読み込む"""
    df = pd.read_csv(path, sep='\t', header=None)
    senses_by_lemma = {}
    for _, row in df.iterrows():
        lemma_pos = str(row.iloc[0]).strip()
        if lemma_pos and lemma_pos.lower() != 'nan':
            senses = [str(v).strip() for v in row.iloc[2:].tolist()
                      if isinstance(v, str) and v.strip()]
            if senses:
                senses_by_lemma[lemma_pos] = senses
    return senses_by_lemma

def load_examples(path):
    """CSVのidから lemma_pos 列を追加"""
    df = pd.read_csv(path)
    m = df['id'].str.extract(r'^(?P<lemma>[A-Za-z\-_]+)\.(?P<pos>[nva])\.\d+')
    df['lemma_pos'] = (m['lemma'] + '.' + m['pos']).fillna('')
    return df

def classify_with_gpt(senses_by_lemma, examples_df):
    """GPTで分類を実行"""
    results = []
    for lemma_pos, group in examples_df.groupby('lemma_pos'):
        senses = senses_by_lemma.get(lemma_pos)
        if not senses:
            # 語義が見つからない場合は None で埋める
            for _, r in group.iterrows():
                results.append({
                    'id': r['id'], 'lemma_pos': lemma_pos, 'text': r['text'],
                    'predicted_sense_idx': None, 'predicted_sense_text': None
                })
            continue

        # ベースプロンプト作成
        prompt_base = f"You are classifying example sentences for the lemma '{lemma_pos}'.\n"
        prompt_base += "Here are the possible senses:\n"
        for i, s in enumerate(senses, 1):
            prompt_base += f"{i}. {s}\n"
        prompt_base += "For each example, respond ONLY with the number of the most appropriate sense.\n"

        # バッチ処理
        for i in range(0, len(group), BATCH_SIZE):
            batch = group.iloc[i:i+BATCH_SIZE]
            batch_prompt = prompt_base + "\nExamples:\n"
            for _, r in batch.iterrows():
                batch_prompt += f"ID: {r['id']}\nSentence: {r['text']}\n"
            batch_prompt += "\nAnswer format: one number per line in the same order as the examples."

            # API呼び出し
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": batch_prompt}],
                temperature=0
            )

            # 数字を抽出
            numbers = re.findall(r"\d+", resp.choices[0].message.content)
            for (idx, r) in enumerate(batch.itertuples(), 0):
                sense_idx = int(numbers[idx]) if idx < len(numbers) else None
                results.append({
                    'id': r.id,
                    'lemma_pos': r.lemma_pos,
                    'text': r.text,
                    'predicted_sense_idx': sense_idx,
                    'predicted_sense_text': senses[sense_idx-1] if sense_idx and 1 <= sense_idx <= len(senses) else None
                })
    return pd.DataFrame(results)

if __name__ == "__main__":
    senses = read_senses_from_excel(DEFS_PATH)
    examples = load_examples(EXAMPLES_PATH)
    out_df = classify_with_gpt(senses, examples)
    out_df.to_csv(OUT_PATH, index=False, encoding='utf-8-sig')
    print(f"分類結果を {OUT_PATH} に保存しました。")