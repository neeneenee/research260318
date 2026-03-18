import sys
import os
import random
from collections import defaultdict
import logging
import numpy as np

# Add the current directory to the sys.path to handle relative imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from slm_interface import SLM
from semeval_utils import (
    generate_sem_eval_2013_no_tokenization,
    generate_sem_eval_2010_no_tokenization,
    evaluate_labeling_2010,
    evaluate_labeling_2013,
    get_n_senses_corr,
)
from wsi_clustering import cluster_inst_ids_representatives
from tqdm import tqdm
from WSISettings import WSISettings

from scipy.optimize import linear_sum_assignment
from sklearn.metrics.cluster import contingency_matrix


def load_gold_key(key_path):
    """Loads a SemEval gold key file."""
    gold_labels = {}
    with open(key_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                inst_id = parts[1]
                # Taking the first sense ID if multiple are provided
                sense_id = parts[2]
                gold_labels[inst_id] = sense_id
    return gold_labels


def calculate_cluster_f1(gold_labels_all, system_labels_all):
    """
    Calculates Macro and Micro F1 for a clustering against a gold standard.
    """
    system_keys = set(system_labels_all.keys())
    gold_labels_all = {k: v for k, v in gold_labels_all.items() if k in system_keys}

    if not gold_labels_all:
        return {"macro_f1": 0.0, "micro_f1": 0.0}

    lemmas = sorted(list(set(k.rsplit('.', 1)[0] for k in gold_labels_all.keys())))
    
    lemma_macro_f1s = []
    total_tp = 0
    total_instances = 0

    for lemma in lemmas:
        inst_ids = [k for k in gold_labels_all if k.startswith(lemma + '.')]
        
        gold_labels_lemma = [gold_labels_all[k] for k in inst_ids]
        system_labels_lemma = [system_labels_all[k] for k in inst_ids]
        
        if not system_labels_lemma:
            continue

        gold_classes, gold_class_indices = np.unique(gold_labels_lemma, return_inverse=True)
        
        try:
            # This may fail if labels are complex types like dicts
            system_classes, system_class_indices = np.unique(system_labels_lemma, return_inverse=True)
        except TypeError:
            # Fallback to string conversion if labels are not sortable/hashable
            system_labels_as_strings = [str(label) for label in system_labels_lemma]
            system_classes, system_class_indices = np.unique(system_labels_as_strings, return_inverse=True)

        cm = contingency_matrix(gold_class_indices, system_class_indices)
        
        row_ind, col_ind = linear_sum_assignment(-cm)
        
        total_tp += cm[row_ind, col_ind].sum()
        total_instances += len(gold_labels_lemma)

        f1s_per_class = []
        for i in range(len(gold_classes)):
            map_result = np.where(row_ind == i)
            if len(map_result[0]) == 0:
                f1s_per_class.append(0.0)
                continue
            
            j = col_ind[map_result[0][0]]

            tp = cm[i, j]
            fp = np.sum(cm[:, j]) - tp
            fn = np.sum(cm[i, :]) - tp
            
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            f1s_per_class.append(f1)
        
        if f1s_per_class:
            lemma_macro_f1s.append(np.mean(f1s_per_class))

    final_macro_f1 = np.mean(lemma_macro_f1s) if lemma_macro_f1s else 0.0
    final_micro_f1 = total_tp / total_instances if total_instances > 0 else 0.0
    
    return {"macro_f1": final_macro_f1, "micro_f1": final_micro_f1}


class WordSenseInductor:
    def __init__(self, lm: SLM):
        self.bilm = lm

    def _perform_wsi_on_ds_gen(
        self, ds_name, gen, wsisettings: WSISettings, eval_proc, gold_key_path, print_progress=False
    ):
        # 1. データ全体をリスト化してシャッフル・分割
        all_instances = list(gen)
        random.shuffle(all_instances)
        n_total = len(all_instances)
        n_train = int(n_total)
        #
        #
        #ココ
        #
        #
        train_data = all_instances[:n_train]
        heldout_data = all_instances[n_train:]

        # 2. held-out (30%) データを書き出し
        if wsisettings.debug_dir:
            os.makedirs(wsisettings.debug_dir, exist_ok=True)
            out_txt_path = os.path.join(
                wsisettings.debug_dir, f"heldout_instances-{ds_name}_ignore_major.txt"
                #
                #
                #ココ
                #
                #
            )
            with open(out_txt_path, "w", encoding="utf-8") as fout:
                for pre, target, post, inst_id in heldout_data:
                    sentence = f"{pre} {target} {post}"
                    fout.write(f"{inst_id}\t{sentence.strip()}\n")

        # 3. 通常WSI処理はtrain_data (70%) のみを使用
        ds_by_target = defaultdict(dict)
        for pre, target, post, inst_id in train_data:
            lemma_pos = inst_id.rsplit(".", 1)[0]
            ds_by_target[lemma_pos][inst_id] = (pre, target, post)

        inst_id_to_sense = {}
        gen = ds_by_target.items()
        if print_progress:
            gen = tqdm(gen, desc=f"predicting substitutes {ds_name}")

        for lemma_pos, inst_id_to_sentence in gen:
            inst_ids_to_representatives = self.bilm.predict_sent_substitute_representatives(
                inst_id_to_sentence=inst_id_to_sentence, wsisettings=wsisettings
            )

            clusters, statistics = cluster_inst_ids_representatives(
                inst_ids_to_representatives=inst_ids_to_representatives,
                max_number_senses=wsisettings.max_number_senses,
                min_sense_instances=wsisettings.min_sense_instances,
                disable_tfidf=wsisettings.disable_tfidf,
                explain_features=True,
            )

            inst_id_to_sense.update(clusters)
            if statistics:
                logging.info("Sense cluster statistics:")
                for idx, (
                    rep_count,
                    best_features,
                    best_features_pmi,
                    best_instance_id,
                ) in enumerate(statistics):
                    best_instance = ds_by_target[lemma_pos][best_instance_id]
                    nice_print_instance = f"{best_instance[0]} -{best_instance[1]}- {best_instance[2]}"
                    logging.info(
                        f"Sense {idx}, # reps: {rep_count}, best feature words: {', '.join(best_features)}."
                        f", best feature words(PMI): {', '.join(best_features_pmi)}."
                        f" closest instance({best_instance_id}):\n---\n{nice_print_instance}\n---\n"
                    )

        # 4. .key ファイルに出力
        out_key_path = None
        if wsisettings.debug_dir:
            out_key_path = os.path.join(
                wsisettings.debug_dir, f"{wsisettings.run_name}-{ds_name}.key"
            )
            if print_progress:
                print(f"writing {ds_name} key file to {out_key_path}")

        # 5. 評価実行（.key 出力に基づく）
        original_scores = eval_proc(inst_id_to_sense, out_key_path)

        # 6. Calculate Cluster F1
        cluster_f1_scores = {"macro_f1": 0.0, "micro_f1": 0.0}
        cluster_f1_scores_ignore_major = {"macro_f1": 0.0, "micro_f1": 0.0}
        if gold_key_path and os.path.exists(gold_key_path):
        	gold_labels = load_gold_key(gold_key_path)
        	cluster_f1_scores = calculate_cluster_f1(gold_labels, inst_id_to_sense)
        	cluster_f1_scores_ignore_major = calculate_cluster_f1_ignore_major_sense(gold_labels, inst_id_to_sense)
        	print("Ignore-major Macro-F1:", cluster_f1_scores_ignore_major["macro_f1"])
        	print("Ignore-major Micro-F1:", cluster_f1_scores_ignore_major["micro_f1"])

        elif print_progress:
            print(f"Gold key file not found at {gold_key_path}, skipping Cluster F1 calculation.")


        return original_scores, cluster_f1_scores, cluster_f1_scores_ignore_major

    @staticmethod
    def _get_score_by_pos(results):
        res_string = ""
        for pos, pos_title in [("v", "VERB"), ("n", "NOUN"), ("j", "ADJ")]:
            aggregated = defaultdict(list)
            for lemmapos in results:
                if lemmapos[-2:] == "." + pos:
                    for metric, score in results[lemmapos].items():
                        aggregated[metric].append(score)
            if aggregated:
                avg = 1
                for metric, listscores in aggregated.items():
                    avg *= np.mean(listscores)
                avg = np.sqrt(avg)
                res_string += (
                    f"{pos_title} "
                    + " ".join(
                        [
                            f"{metric}: {np.mean(listscores)*100:.2f}"
                            for metric, listscores in aggregated.items()
                        ]
                    )
                )
                res_string += f" AVG: {avg*100:.2f}\n"
        return res_string

    def run(self, wsisettings: WSISettings, print_progress=False):
        # SemEval target: 例 "book.n"
        # SemEval instance: 例 "book.n.12"

        # --- 2013用tagセット ---
        # with open("semeval_tag.py", "w") as filesem:
        #     filesem.write("0")

        # (scores2013, corr), cluster_f1_2013 = self._perform_wsi_on_ds_gen(
        #     "SemEval2013",
        #     generate_sem_eval_2013_no_tokenization(
        #         "./resources/SemEval-2013-Task-13-test-data"
        #     ),
        #     wsisettings,
        #     lambda inst2sense, outkey: evaluate_labeling_2013(
        #         "./resources/SemEval-2013-Task-13-test-data", inst2sense, outkey
        #     ),
        #     gold_key_path="./resources/SemEval-2013-Task-13-test-data/keys/gold/all.key",
        #     print_progress=print_progress,
        # )

        # fnmi = scores2013["all"]["FNMI"]
        # fbc = scores2013["all"]["FBC"]
        # f1_score = 2 * fnmi * fbc / (fnmi + fbc) if (fnmi + fbc) > 0 else 0.0
        # macro_f1_2013 = cluster_f1_2013["macro_f1"]
        # micro_f1_2013 = cluster_f1_2013["micro_f1"]

        # msg = (
        #     "SemEval 2013 FNMI %.2f FBC %.2f F1 %.2f AVG %.2f Macro-F1 %.2f Micro-F1 %.2f"
        #     % (fnmi * 100, fbc * 100, f1_score * 100, np.sqrt(fnmi * fbc) * 100, macro_f1_2013 * 100, micro_f1_2013 * 100)
        # )
        # msg += "\n" + WordSenseInductor._get_score_by_pos(scores2013)
        # for pos in corr:
        #     msg += f"# senses correlation(p-value) {pos}: {corr[pos][0]*100:.2f}({corr[pos][1]*100:.2f})\n"
        # logging.info(msg)
        # if print_progress:
        #     print(msg)

        # --- 2010用tagセット ---
        with open("semeval_tag.py", "w") as filesem:
            filesem.write("1")

        (scores2010, corr), cluster_f1_2010, cluster_f1_2010_ignore_major = self._perform_wsi_on_ds_gen(
            "SemEval2010",
            generate_sem_eval_2010_no_tokenization(
                "./resources/SemEval-2010/test_data"
            ),
            wsisettings,
            lambda inst2sense, outkey: evaluate_labeling_2010(
                "./resources/SemEval-2010/evaluation/", inst2sense, outkey
            ),
            gold_key_path="./resources/SemEval-2010/evaluation/unsup_eval/keys/all.key",
            print_progress=print_progress,
        )

        fscore = scores2010["all"]["FScore"]
        v_measure = scores2010["all"]["V-Measure"]
        macro_f1_2010 = cluster_f1_2010["macro_f1"]
        micro_f1_2010 = cluster_f1_2010["micro_f1"]
        macro_f1_2010_im = cluster_f1_2010_ignore_major["macro_f1"]
        micro_f1_2010_im = cluster_f1_2010_ignore_major["micro_f1"]

        msg = "SemEval 2010 FScore %.2f V-Measure %.2f AVG %.2f Macro-F1 %.2f Micro-F1 %.2f ignore_major_Macro-F1 %.2f ignore_major_Micro-F1 %.2f" % (
            fscore * 100,
            v_measure * 100,
            np.sqrt(fscore * v_measure) * 100,
            macro_f1_2010 * 100,
            micro_f1_2010 * 100,
            macro_f1_2010_im * 100,
            micro_f1_2010_im * 100,
        )
        msg += "\n" + WordSenseInductor._get_score_by_pos(scores2010)
        for pos in corr:
            msg += f"# senses correlation(p-value) {pos}: {corr[pos][0]*100:.2f}({corr[pos][1]*100:.2f})\n"
        logging.info(msg)
        if print_progress:
            print(msg)

        return scores2010["all"], None


def calculate_cluster_f1_ignore_major_sense(gold_labels_all, system_labels_all):
    """
    各単語で最も頻出する gold sense を無視し、
    2番目以降の sense のみで Macro/Micro F1 を計算する。
    """
    system_keys = set(system_labels_all.keys())
    gold_labels_all = {k: v for k, v in gold_labels_all.items() if k in system_keys}

    if not gold_labels_all:
        logging.warning("Gold labels are empty, returning 0 for ignore-major F1.")
        return {"macro_f1": 0.0, "micro_f1": 0.0}

    lemmas = sorted(list(set(k.rsplit('.', 1)[0] for k in gold_labels_all.keys())))
    logging.info(f"Found {len(lemmas)} lemmas for ignore-major F1 calculation.")

    lemma_macro_f1s = []
    total_tp = 0
    total_instances = 0

    for lemma in lemmas:
        inst_ids = [k for k in gold_labels_all if k.startswith(lemma + '.')]

        # gold と system の対応データ
        gold_labels_lemma = [gold_labels_all[k] for k in inst_ids]
        system_labels_lemma = [system_labels_all[k] for k in inst_ids]

        # 一番メジャーな gold sense を特定
        counts = defaultdict(int)
        for g in gold_labels_lemma:
            counts[g] += 1
        
        if not counts:
            logging.warning(f"No gold labels for lemma {lemma}, skipping.")
            continue

        major_sense = max(counts.items(), key=lambda x: x[1])[0]
        logging.info(f"For lemma {lemma}, major sense is {major_sense} with {counts[major_sense]} instances out of {len(gold_labels_lemma)}.")

        # major sense を除外
        filtered = [(g, s) for g, s in zip(gold_labels_lemma, system_labels_lemma) if g != major_sense]
        
        if len(filtered) == 0:
            logging.info(f"No instances left for lemma {lemma} after removing major sense. Skipping.")
            continue
        
        logging.info(f"For lemma {lemma}, {len(filtered)} instances remaining after removing major sense.")

        gold_filtered, system_filtered = zip(*filtered)

        # index に変換
        gold_classes, gold_class_indices = np.unique(gold_filtered, return_inverse=True)
        try:
            system_classes, system_class_indices = np.unique(system_filtered, return_inverse=True)
        except TypeError:
            system_filtered_str = [str(x) for x in system_filtered]
            system_classes, system_class_indices = np.unique(system_filtered_str, return_inverse=True)

        # contingency matrix
        cm = contingency_matrix(gold_class_indices, system_class_indices)

        # Hungarian matching
        row_ind, col_ind = linear_sum_assignment(-cm)

        # Micro-F1 用に
        total_tp += cm[row_ind, col_ind].sum()
        total_instances += len(gold_filtered)

        # Macro-F1 計算
        f1s_per_class = []
        for i in range(len(gold_classes)):
            matched = np.where(row_ind == i)[0]
            if len(matched) == 0:
                f1s_per_class.append(0.0)
                continue

            j = col_ind[matched[0]]
            tp = cm[i, j]
            fp = np.sum(cm[:, j]) - tp
            fn = np.sum(cm[i, :]) - tp

            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            f1s_per_class.append(f1)

        lemma_macro_f1s.append(np.mean(f1s_per_class))
        logging.info(f"Lemma {lemma}: Macro-F1 = {np.mean(f1s_per_class)}")


    final_macro_f1 = np.mean(lemma_macro_f1s) if lemma_macro_f1s else 0.0
    final_micro_f1 = total_tp / total_instances if total_instances > 0 else 0.0
    
    logging.info(f"Final ignore-major scores: Macro-F1={final_macro_f1}, Micro-F1={final_micro_f1}")
    
    return {"macro_f1": final_macro_f1, "micro_f1": final_micro_f1}
