def context_semeval_2013(target_label: str):
    """指定したラベルに基づいてSemEval 2013データを読み込み、処理する"""
    # spaCyの言語モデルをロード
    nlp = spacy.load("en_core_web_sm", disable=['ner', 'parser'])

    # ファイルパス
    print("0"+target_label)
    base_name = '.'.join(target_label.split('.')[:2])
    print("1"+base_name)
    xml_filename = f"{base_name}.xml"

    in_xml_path = f"./resources/SemEval-2013-Task-13-test-data/contexts/xml-format/" + xml_filename
    print("2"+in_xml_path)
    gold_key_path = f"./resources/SemEval-2013-Task-13-test-data/keys/gold/all.key"

    # 指定したラベルに一致するインスタンスIDを収集
    instid_in_key = set()
    with open(gold_key_path, encoding="utf-8") as fin_key:
        for line in fin_key:
            lemma_pos, inst_id, _ = line.strip().split(maxsplit=2)
            if lemma_pos == target_label:
                instid_in_key.add(inst_id)

    # XMLファイルを解析
    et_xml = ElementTree.parse(in_xml_path)
    root = et_xml.getroot()

    # 各単語とインスタンスを繰り返し処理し、一致するコンテクストを見つける
    for word in root:
        for inst in word:
            inst_id = inst.attrib['id']
            if inst_id not in instid_in_key:
                # ターゲットラベルに一致しないインスタンスはスキップ
                continue

            # コンテクスト要素を抽出
            context = inst.find("context")
            if context is None:
                continue

            # 文脈のテキストを抽出（前後の文脈とターゲット単語）
            before, target, after = list(context.itertext())
           
            # 完全な文脈、ターゲット単語の位置、インスタンスIDを返す
            return before.strip + target.strip() + after.strip()