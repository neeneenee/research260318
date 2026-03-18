from typing import Dict, List, Tuple
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.pipeline import make_pipeline
from collections import Counter
import numpy as np
import logging
from scipy.spatial.distance import pdist, cdist
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.svm import LinearSVC
from sklearn.preprocessing import normalize

import pickle
import os
import spacy


# with open('gold_n_senses.pickle', 'rb') as fin:
#     gold_n_senses = pickle.load(fin)

import xml.etree.ElementTree as ET

def context_semeval_2013(target_label: str):
    """指定したラベルに基づいてSemEval 2013データを読み込み、処理する"""
    # spaCyの言語モデルをロード
    nlp = spacy.load("en_core_web_sm", disable=['ner', 'parser'])

    base_name = '.'.join(target_label.split('.')[:2])
    xml_filename = f"{base_name}.xml"
    in_xml_path = f"./resources/SemEval-2013-Task-13-test-data/contexts/xml-format/" + xml_filename
    #gold_key_path = f"./resources/SemEval-2013-Task-13-test-data/keys/gold/all.key"

    with open(in_xml_path, encoding="utf-8") as fin_xml: #, open(gold_key_path, encoding="utf-8") as fin_key:

        # 指定したラベルに一致するインスタンスIDを収集
        instid_in_key = set()
        
        #for line in fin_key:
        #    lemma_pos, inst_id, _ = line.strip().split(maxsplit=2) 
        #    #print(inst_id)
        #    if lemma_pos == target_label:
        #        instid_in_key.add(inst_id)
        #        #print(inst_id)←出力なし

        

        # XMLファイルを解析
        et_xml = ET.parse(in_xml_path)
        root = et_xml.getroot()

        # 各単語とインスタンスを繰り返し処理し、一致するコンテクストを見つける
        for instance in root.findall(".//instance"):
            inst_id = instance.attrib.get("id")
            
            # 指定した instance id に一致するか確認
            if inst_id == target_label:
                # インスタンス内のテキストを取得
                sentence = instance.text
                return sentence


def context_semeval_2010(target_label: str):

    base_path = f"./resources/SemEval-2010/test_data/"
    if '.n.' in target_label:
        path = os.path.join(base_path, 'nouns')
    elif '.v.' in target_label:
        path = os.path.join(base_path, 'verbs')
    
    # XMLファイルの検索
    xml_filename = '.'.join(target_label.split('.')[:2]) + '.xml'
    xml_path = os.path.join(path, xml_filename)

    #print(xml_path)

    # XMLファイルを解析してターゲット文を抽出
    tree = ET.parse(xml_path)
    root = tree.getroot()

    for instance in root.findall(target_label):
        #inst_id = instance.attrib.get("id")
            
            # 指定した instance id に一致するか確認
        
            # インスタンス内のテキストを取得
        sentence = "".join(instance.itertext())
        #sentence = sentence.replace("<TargetSentence>", "")#.replace("</TargetSentence>", "")
        return sentence

    return None






def cluster_inst_ids_representatives(inst_ids_to_representatives: Dict[str, List[Dict[str, int]]],
                                     max_number_senses: float,min_sense_instances:int,
                                     disable_tfidf: bool, explain_features: bool) -> Tuple[
    Dict[str, Dict[str, int]], List]:
    global gold_n_senses

    """
    preforms agglomerative clustering on representatives of one SemEval target
    :param inst_ids_to_representatives: map from SemEval instance id to list of representatives
    :param n_clusters: fixed number of clusters to use
    :param disable_tfidf: disable tfidf processing of feature words
    :return: map from SemEval instance id to soft membership of clusters and their weight
    """
    
    inst_ids_ordered = list(inst_ids_to_representatives.keys())
    lemma = inst_ids_ordered[0].rsplit('.', 1)[0]
    logging.info('clustering lemma %s' % lemma)
    representatives = [y for x in inst_ids_ordered for y in inst_ids_to_representatives[x]]
    n_represent = len(representatives) // len(inst_ids_ordered)
    dict_vectorizer = DictVectorizer(sparse=False)
    rep_mat = dict_vectorizer.fit_transform(representatives)
    # to_pipeline = [dict_vectorizer]
    if disable_tfidf:
        transformed = rep_mat
    else:
        transformed = TfidfTransformer(norm=None).fit_transform(rep_mat).todense()


    metric = 'cosine'
    method = 'average'
    dists = pdist(transformed, metric=metric)
    Z = linkage(dists, method=method, metric=metric)

    distance_crit = Z[-max_number_senses, 2]

    labels = fcluster(Z, distance_crit,
                      'distance') - 1

    n_senses = np.max(labels) + 1

    senses_n_domminates = Counter()
    instance_senses = {}
    for i, inst_id in enumerate(inst_ids_ordered):
        inst_id_clusters = Counter(labels[i * n_represent:
                                          (i + 1) * n_represent])
        instance_senses[inst_id] = inst_id_clusters
        senses_n_domminates[inst_id_clusters.most_common()[0][0]] += 1

    big_senses = [x for x in senses_n_domminates if senses_n_domminates[x] >= min_sense_instances]

    sense_means = np.zeros((n_senses, transformed.shape[1]))
    for sense_idx in range(n_senses):
        idxs_this_sense = np.where(labels == sense_idx)
        cluster_center = np.mean(np.array(transformed)[idxs_this_sense], 0)
        sense_means[sense_idx] = cluster_center

    sense_remapping = {}
    if min_sense_instances > 0:
        dists = cdist(sense_means, sense_means, metric='cosine')
        closest_senses = np.argsort(dists, )[:, ]

        for sense_idx in range(n_senses):
            for closest_sense in closest_senses[sense_idx]:
                if closest_sense in big_senses:
                    sense_remapping[sense_idx] = closest_sense
                    break
        new_order_of_senses = list(set(sense_remapping.values()))
        sense_remapping = dict((k, new_order_of_senses.index(v)) for k, v in sense_remapping.items())

        labels = np.array([sense_remapping.get(x, x) for x in labels])


    best_instance_for_sense = {}
    senses = {}
    for inst_id, inst_id_clusters in instance_senses.items():
        senses_inst = {}
        for sense_idx, count in inst_id_clusters.most_common():
            if sense_remapping:
                sense_idx = sense_remapping[sense_idx]
            senses_inst[f'{lemma}.sense.{sense_idx}'] = count
            if sense_idx not in best_instance_for_sense:
                best_instance_for_sense[sense_idx] = (count, inst_id)
            else:
                current_count, current_best_inst = best_instance_for_sense[sense_idx]
                if current_count < count:
                    best_instance_for_sense[sense_idx] = (count, inst_id)

        senses[inst_id] = senses_inst

    label_count = Counter(labels)
    statistics = []
    if len(label_count) > 1 and explain_features:
        svm = LinearSVC(class_weight='balanced', penalty='l1', dual=False)
        svm.fit(rep_mat, labels)

        coefs = svm.coef_
        top_coefs = np.argpartition(coefs, -10)[:, -10:]
        if top_coefs.shape[0] == 1:
            top_coefs = [top_coefs[0], -top_coefs[0]]

        rep_arr = np.asarray(rep_mat)
        totals_cols = rep_arr.sum(0)

        p_feats = totals_cols / transformed.shape[0]

        for sense_idx, top_coef_sense in enumerate(top_coefs):
            count_reps = label_count[sense_idx]
            # p_sense = count_reps / transformed.shape[0]
            count_sense_feat = rep_arr[np.where(labels == sense_idx)]
            p_sense_feat = count_sense_feat.sum(0) / transformed.shape[0]

            pmis_proxy = p_sense_feat / (p_feats + 0.00000001)
            best_features_pmi_idx = np.argpartition(pmis_proxy, -10)[-10:]

            closest_instance = best_instance_for_sense[sense_idx][1]
            best_features = [dict_vectorizer.feature_names_[x] for x in top_coef_sense]
            best_features_pmi = [dict_vectorizer.feature_names_[x] for x in best_features_pmi_idx]

            # logging.info(f'sense #{sense_idx+1} ({label_count[sense_idx]} reps) best features: {best_features}')
            statistics.append((count_reps, best_features, best_features_pmi, closest_instance))

    

    # 関数の最後のreturnの直前に以下を追加
    import random  # 追加
    #print("\n=== クラスタごとの分布 ===")
    #for inst_id, clusters in senses.items():
    #    print(f"インスタンス: {inst_id}")
    #    for sense, count in clusters.items():
    #        print(f"  意味クラスタ: {sense} (出現数: {count})")
    #    print("-" * 30)
    

    representative_instances = {}  # クラスタごとに代表インスタンスを保持する辞書

    # 各クラスタに割り当てられたインスタンスを集める
    for inst_id, clusters in instance_senses.items():
        for sense_idx, count in clusters.items():
            if sense_remapping:
                sense_idx = sense_remapping[sense_idx]
            if sense_idx not in representative_instances:
                representative_instances[sense_idx] = []
            representative_instances[sense_idx].append(inst_id)

    with open('semeval_tag.py', 'r') as filesem:
        tag = filesem.read().strip()

    if tag == '0':
        with open("result_inst2013-train260201.txt", "a") as f:
            # クラスタごとに代表インスタンスを5〜10個表示
            f.write("\n\n=== クラスタごとの特徴と代表インスタンス ===\n")
            for idx, (count_reps, best_features, best_features_pmi, closest_instance) in enumerate(statistics):
                f.write(f"クラスタ {idx + 1} (代表数: {count_reps})"+ "\n")
                f.write(f"  特徴語 (SVM): {best_features}" + "\n")
                f.write(f"  特徴語 (PMI): {best_features_pmi}" + "\n")

                # クラスタ内から5〜10個の代表インスタンスをランダムに取得
                selected_instances = random.sample(representative_instances[idx], min(20, len(representative_instances[idx])))
                f.write("  代表インスタンス: \n")
                for inst in selected_instances:
                    f.write(f"    - {inst}" + "\n")
                    context = context_semeval_2013(inst)
                    f.write(f"      - {context}" + "\n")
                f.write("-" * 30 + "\n")
                pass


    elif tag == '1':
        with open("result_inst2010-train260201.txt", "a") as f:
            # クラスタごとに代表インスタンスを5〜10個表示
            f.write("\n\n=== クラスタごとの特徴と代表インスタンス ===\n")
            for idx, (count_reps, best_features, best_features_pmi, closest_instance) in enumerate(statistics):
                f.write(f"クラスタ {idx + 1} (代表数: {count_reps})"+ "\n")
                f.write(f"  特徴語 (SVM): {best_features}" + "\n")
                f.write(f"  特徴語 (PMI): {best_features_pmi}" + "\n")

                # クラスタ内から5〜10個の代表インスタンスをランダムに取得
                selected_instances = random.sample(representative_instances[idx], min(20, len(representative_instances[idx])))
                f.write("  代表インスタンス: \n")
                for inst in selected_instances:
                    f.write(f"    - {inst}" + "\n")
                    context = context_semeval_2010(inst)
                    f.write(f"      - {context}" + "\n")
                f.write("-" * 30 + "\n")
                pass


    else:
            pass
        
    

    return senses, statistics