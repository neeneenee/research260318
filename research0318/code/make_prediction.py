import openai
import re
import csv
import time

client = openai.OpenAI(api_key="")  #

def split_senses(text):
    blocks = re.split(r'={3,}\s*クラスタごとの特徴と代表インスタンス\s*={3,}', text)
    sense_blocks = []
    for block in blocks:
        m = re.search(r'(\w+\.\w+)', block)
        if m:
            sense_name = m.group(1)
            sense_blocks.append((sense_name, block))
    return sense_blocks

def extract_clusters(block):
    pattern = r'クラスタ\s*\d+.*?\n\s*特徴語 \(SVM\): \[(.*?)\]\n\s*特徴語 \(PMI\): \[(.*?)\]\n\s*代表インスタンス:\s*((?:\s+- .*?\n)+)'
    clusters = []
    for match in re.finditer(pattern, block):
        svm = [w.strip("' ") for w in match.group(1).split(',')]
        pmi = [w.strip("' ") for w in match.group(2).split(',')]
        instances = re.findall(r'- [\w\.]+\d*\n\s+- (.*?)(?=\n|$)', match.group(3))
        clusters.append({
            'svm': svm,
            'pmi': pmi,
            'instances': instances  # すべてのインスタンスを使用
        })
    return clusters

def gpt_define(cluster, sense):
    prompt = f"""Sense: {sense}
    SVM keywords: {', '.join(cluster['svm'])}
    PMI keywords: {', '.join(cluster['pmi'])}
    Representative examples: {' '.join(cluster['instances'])}
    Generate a concise, one-sentence English definition that best describes the main meaning of this cluster.
    """
    for _ in range(3):  # 失敗時は3回リトライ
        try:
            response = client.chat.completions.create(
                model="gpt-4o",  # gpt-4o推奨、必要なら他の4系でもOK
                messages=[{"role": "user", "content": prompt}]
            )
            definition = response.choices[0].message.content.strip().replace('\n', ' ')
            return definition
        except Exception as e:
            print(f"API Error: {e}, retrying in 5s...")
            time.sleep(5)
    return "Definition generation failed"

def main():
    input_file = "result_inst2013-train10.txt"  # 必要ならフルパスに修正
    output_file = "all_senses_definitions2013_train10.tsv"
    with open(input_file, encoding='utf-8') as f:
        text = f.read()
    sense_blocks = split_senses(text)
    all_rows = []
    for sense_name, block in sense_blocks:
        print(f"Processing {sense_name} ...")
        clusters = extract_clusters(block)
        definitions = []
        for i, cluster in enumerate(clusters):
            print(f"  Cluster {i+1}/{len(clusters)} ...")
            definition = gpt_define(cluster, sense_name)
            print(f"    → {definition}")
            definitions.append(definition)
        # 1行に語義名＋定義文を横並びで
        row = [sense_name, "    Definition sentences     "] + definitions
        all_rows.append(row)
    # 最大クラスタ数に列幅合わせ
    max_clusters = max(len(row)-2 for row in all_rows)
    for row in all_rows:
        while len(row)-2 < max_clusters:
            row.append("")
    # 書き出し
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        for row in all_rows:
            writer.writerow(row)
    print("出力完了:", output_file)

if __name__ == '__main__':
    main()
