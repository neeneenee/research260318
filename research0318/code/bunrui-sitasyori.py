#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import re

# 入力と出力のファイル名
INPUT_PATH = "heldout_instances-SemEval2013_train10.txt"
OUTPUT_PATH = "heldout_instances-SemEval2013_train10.tsv"

rows = []
with open(INPUT_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        # 最初の空白で分割（IDと文章）
        parts = re.split(r'\s+', line, maxsplit=1)
        if len(parts) == 1:
            ex_id, text = parts[0], ""
        else:
            ex_id, text = parts[0], parts[1]
        rows.append([ex_id, text])

# CSVとして保存
with open(OUTPUT_PATH, 'w', newline='', encoding='utf-8-sig') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["id", "text"])
    writer.writerows(rows)

print(f"{OUTPUT_PATH} に {len(rows)} 行を書き込みました。")

