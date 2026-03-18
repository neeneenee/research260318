import sys
import os
import random
from collections import defaultdict
import logging
import numpy as np
import argparse
from typing import Optional, Dict, Tuple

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

# sklearn で V-measure / NMI
from sklearn.metrics import v_measure_score, normalized_mutual_info_score


# ============================
# Key読み込み & 追加評価（2010用）
# ============================

def load_gold_key(key_path: str) -> Dict[str, str]:
    """Loads a SemEval gold key file (first sense only)."""
    gold_labels: Dict[str, str] = {}
    with open(key_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                inst_id = parts[1]
                sense_id = parts[2]  # first sense
                gold_labels[inst_id] = sense_id
    return gold_labels


def _safe_align_labels(gold: Dict[str, str], system: Dict[str, str]) -> Tuple[list, list, list]:
    """Align by common instance IDs."""
    keys = sorted(set(gold.keys()) & set(system.keys()))
    g = [gold[k] for k in keys]
    s = [system[k] for k in keys]
    return keys, g, s


def _build_contingency_counts(g_labels: list, s_labels: list):
    """
    Build contingency as dict counts plus cluster sizes.
    Returns:
      - inter: dict[(g_idx, s_idx)] = n
      - g_size: dict[g_idx] = size
      - s_size: dict[s_idx] = size
      - N: total
    """
    g_map = {}
    s_map = {}
    g_idx_list = []
    s_idx_list = []

    for gl in g_labels:
        if gl not in g_map:
            g_map[gl] = len(g_map)
        g_idx_list.append(g_map[gl])

    for sl in s_labels:
        if sl not in s_map:
            s_map[sl] = len(s_map)
        s_idx_list.append(s_map[sl])

    inter = defaultdict(int)
    g_size = defaultdict(int)
    s_size = defaultdict(int)

    for gi, si in zip(g_idx_list, s_idx_list):
        inter[(gi, si)] += 1
        g_size[gi] += 1
        s_size[si] += 1

    N = len(g_idx_list)
    return inter, g_size, s_size, N

def normalize_inst_id_to_label(inst_id_to_sense: Dict[str, object]) -> Dict[str, str]:
    """
    clusters の value が dict / tuple / list でも、
    ラベルとして使えるスカラー(str)に正規化する。
    """
    out = {}
    for k, v in inst_id_to_sense.items():
        # すでにスカラーならそのまま
        if isinstance(v, (str, int)):
            out[k] = str(v)
        # dict ならよくあるキーから取る
        elif isinstance(v, dict):
            if "sense" in v:
                out[k] = str(v["sense"])
            elif "cluster" in v:
                out[k] = str(v["cluster"])
            else:
                # 最後の手段：文字列化
                out[k] = str(v)
        # tuple / list の場合
        elif isinstance(v, (tuple, list)) and len(v) > 0:
            out[k] = str(v[0])
        else:
            out[k] = str(v)
    return out



def compute_pairwise_f_fast(g_labels: list, s_labels: list) -> Tuple[float, float, float]:
    """
    Efficient Paired F-score using cluster intersections:
      TP = sum_{g,s} C(n_gs,2)
      FP = sum_{s} C(n_s,2) - TP
      FN = sum_{g} C(n_g,2) - TP
    """
    inter, g_size, s_size, N = _build_contingency_counts(g_labels, s_labels)

    def comb2(x: int) -> int:
        return x * (x - 1) // 2

    tp = sum(comb2(n) for n in inter.values())
    sum_sys = sum(comb2(n) for n in s_size.values())
    sum_gold = sum(comb2(n) for n in g_size.values())

    fp = sum_sys - tp
    fn = sum_gold - tp

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f


def compute_b3_fast(g_labels: list, s_labels: list) -> Tuple[float, float, float]:
    """
    Efficient B³:
      Precision = (1/N) * sum_{s,g} n_sg^2 / n_s
      Recall    = (1/N) * sum_{s,g} n_sg^2 / n_g
    """
    inter, g_size, s_size, N = _build_contingency_counts(g_labels, s_labels)
    if N == 0:
        return 0.0, 0.0, 0.0

    p_sum = 0.0
    r_sum = 0.0
    for (gi, si), n in inter.items():
        p_sum += (n * n) / float(s_size[si])
        r_sum += (n * n) / float(g_size[gi])

    P = p_sum / float(N)
    R = r_sum / float(N)
    F = 2 * P * R / (P + R) if (P + R) > 0 else 0.0
    return P, R, F


def compute_semeval2010_metrics_from_labels(g_labels: list, s_labels: list) -> Dict[str, float]:
    """
    Returns dict with:
      - V-Measure
      - NMI
      - Paired-F (and P/R)
      - B3-F (and P/R)
    """
    # NMI / V-measure (sklearn)
    nmi = float(normalized_mutual_info_score(g_labels, s_labels))
    v_m = float(v_measure_score(g_labels, s_labels))

    # Paired F (fast)
    pf_p, pf_r, pf_f = compute_pairwise_f_fast(g_labels, s_labels)

    # B3 (fast)
    b3_p, b3_r, b3_f = compute_b3_fast(g_labels, s_labels)

    return {
        "NMI": nmi,
        "V-Measure": v_m,
        "Paired-P": float(pf_p),
        "Paired-R": float(pf_r),
        "Paired-F": float(pf_f),
        "B3-P": float(b3_p),
        "B3-R": float(b3_r),
        "F-B3": float(b3_f),
    }


# ============================
# 既存: Cluster F1（そのまま）
# ============================

def calculate_cluster_f1(gold_labels_all, system_labels_all):
    """
    Calculates Macro and Micro F1 for a clustering against a gold standard.
    """
    system_keys = set(system_labels_all.keys())
    gold_labels_all = {k: v for k, v in gold_labels_all.items() if k in system_keys}

    if not gold_labels_all:
        return {"macro_f1": 0.0, "micro_f1": 0.0}

    lemmas = sorted(list(set(k.rsplit(".", 1)[0] for k in gold_labels_all.keys())))

    lemma_macro_f1s = []
    total_tp = 0
    total_instances = 0

    for lemma in lemmas:
        inst_ids = [k for k in gold_labels_all if k.startswith(lemma + ".")]

        gold_labels_lemma = [gold_labels_all[k] for k in inst_ids]
        system_labels_lemma = [system_labels_all[k] for k in inst_ids]

        if not system_labels_lemma:
            continue

        gold_classes, gold_class_indices = np.unique(gold_labels_lemma, return_inverse=True)

        try:
            _, system_class_indices = np.unique(system_labels_lemma, return_inverse=True)
        except TypeError:
            system_labels_as_strings = [str(label) for label in system_labels_lemma]
            _, system_class_indices = np.unique(system_labels_as_strings, return_inverse=True)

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

    return {"macro_f1": float(final_macro_f1), "micro_f1": float(final_micro_f1)}


# ============================
# Main WSI
# ============================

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

        # NOTE: 現状 train=0.9（heldout 0.1）
        n_train = int(n_total * 1.0)
        #
        #
        #
        #


        train_data = all_instances[:n_train]
        heldout_data = all_instances[n_train:]

        # 2. held-out データを書き出し
        if wsisettings.debug_dir:
            os.makedirs(wsisettings.debug_dir, exist_ok=True)
            out_txt_path = os.path.join(wsisettings.debug_dir, f"heldout_instances-{ds_name}_train260201.txt")
            #
            #
            #
            #

            with open(out_txt_path, "w", encoding="utf-8") as fout:
                for pre, target, post, inst_id in heldout_data:
                    sentence = f"{pre} {target} {post}"
                    fout.write(f"{inst_id}\t{sentence.strip()}\n")

        # 3. WSI 処理
        ds_by_target = defaultdict(dict)
        for pre, target, post, inst_id in train_data:
            lemma_pos = inst_id.rsplit(".", 1)[0]
            ds_by_target[lemma_pos][inst_id] = (pre, target, post)

        inst_id_to_sense = {}
        gen2 = ds_by_target.items()
        if print_progress:
            gen2 = tqdm(gen2, desc=f"predicting substitutes {ds_name}")

        for lemma_pos, inst_id_to_sentence in gen2:
            inst_ids_to_representatives = self.bilm.predict_sent_substitute_representatives(
                inst_id_to_sentence=inst_id_to_sentence, wsisettings=wsisettings
            )

            clusters, statistics = cluster_inst_ids_representatives(
                inst_ids_to_representatives=inst_ids_to_representatives,
                max_number_senses=wsisettings.max_number_senses,
                min_sense_instances=wsisettings.min_sense_instances,
                disable_tfidf=getattr(wsisettings, "disable_tfidf", False),
                explain_features=True,
            )

            inst_id_to_sense.update(clusters)
            if statistics:
                logging.info("Sense cluster statistics:")
                for idx, (rep_count, best_features, best_features_pmi, best_instance_id) in enumerate(statistics):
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
            out_key_path = os.path.join(wsisettings.debug_dir, f"{wsisettings.run_name}-{ds_name}.key")
            if print_progress:
                print(f"writing {ds_name} key file to {out_key_path}")

        # 5. SemEval公式の評価（既存）
        original_scores = eval_proc(inst_id_to_sense, out_key_path)

        # 6. Cluster F1（既存）
        cluster_f1_scores = {"macro_f1": 0.0, "micro_f1": 0.0}
        if gold_key_path and os.path.exists(gold_key_path):
            gold_labels = load_gold_key(gold_key_path)
            norm_inst = normalize_inst_id_to_label(inst_id_to_sense)
            cluster_f1_scores = calculate_cluster_f1(gold_labels, norm_inst)

        elif print_progress:
            print(f"Gold key file not found at {gold_key_path}, skipping Cluster F1 calculation.")

        # 7. 追加: SemEval2010用の4指標をまとめて計算（goldがある時だけ）
        extra_metrics = {}
        if ds_name == "SemEval2010" and gold_key_path and os.path.exists(gold_key_path):
            gold_labels = load_gold_key(gold_key_path)
            norm_inst = normalize_inst_id_to_label(inst_id_to_sense)
            _, g_list, s_list = _safe_align_labels(gold_labels, norm_inst)
            extra_metrics = compute_semeval2010_metrics_from_labels(g_list, s_list)


        return original_scores, cluster_f1_scores, extra_metrics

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
                    + " ".join([f"{metric}: {np.mean(listscores)*100:.2f}" for metric, listscores in aggregated.items()])
                )
                res_string += f" AVG: {avg*100:.2f}\n"
        return res_string

    def run(self, wsisettings: WSISettings, print_progress=False):
        # --- 2013用tagセット ---
        with open("semeval_tag.py", "w") as filesem:
            filesem.write("0")

        (scores2013, corr), cluster_f1_2013, _extra2013 = self._perform_wsi_on_ds_gen(
            "SemEval2013",
            generate_sem_eval_2013_no_tokenization("./resources/SemEval-2013-Task-13-test-data"),
            wsisettings,
            lambda inst2sense, outkey: evaluate_labeling_2013(
                "./resources/SemEval-2013-Task-13-test-data", inst2sense, outkey
            ),
            gold_key_path="./resources/SemEval-2013-Task-13-test-data/keys/gold/all.key",
            print_progress=print_progress,
        )

        fnmi = scores2013["all"]["FNMI"]
        fbc = scores2013["all"]["FBC"]
        f1_score = 2 * fnmi * fbc / (fnmi + fbc) if (fnmi + fbc) > 0 else 0.0
        macro_f1_2013 = cluster_f1_2013["macro_f1"]
        micro_f1_2013 = cluster_f1_2013["micro_f1"]

        msg = (
            "SemEval 2013 FNMI %.2f FBC %.2f F1 %.2f AVG %.2f Macro-F1 %.2f Micro-F1 %.2f"
            % (
                fnmi * 100,
                fbc * 100,
                f1_score * 100,
                np.sqrt(fnmi * fbc) * 100,
                macro_f1_2013 * 100,
                micro_f1_2013 * 100,
            )
        )
        msg += "\n" + WordSenseInductor._get_score_by_pos(scores2013)
        for pos in corr:
            msg += f"# senses correlation(p-value) {pos}: {corr[pos][0]*100:.2f}({corr[pos][1]*100:.2f})\n"
        logging.info(msg)
        if print_progress:
            print(msg)

        # --- 2010用tagセット ---
        with open("semeval_tag.py", "w") as filesem:
            filesem.write("1")

        (scores2010, corr), cluster_f1_2010, extra2010 = self._perform_wsi_on_ds_gen(
            "SemEval2010",
            generate_sem_eval_2010_no_tokenization("./resources/SemEval-2010/test_data"),
            wsisettings,
            lambda inst2sense, outkey: evaluate_labeling_2010(
                "./resources/SemEval-2010/evaluation/", inst2sense, outkey
            ),
            gold_key_path="./resources/SemEval-2010/evaluation/unsup_eval/keys/all.key",
            print_progress=print_progress,
        )

        # 既存（公式）:
        fscore = scores2010["all"].get("FScore", 0.0)
        v_measure_official = scores2010["all"].get("V-Measure", 0.0)

        macro_f1_2010 = cluster_f1_2010["macro_f1"]
        micro_f1_2010 = cluster_f1_2010["micro_f1"]

        # 追加（あなたが欲しい4指標）:
        v_m = extra2010.get("V-Measure", v_measure_official)
        nmi = extra2010.get("NMI", scores2010["all"].get("NMI", 0.0))
        pf = extra2010.get("Paired-F", scores2010["all"].get("FScore", 0.0))  # fallback
        fb3 = extra2010.get("F-B3", scores2010["all"].get("F-B3", 0.0))

        # scores2010["all"] にも入れておく（後段の集計・表出しに便利）
        scores2010["all"]["V-Measure"] = v_m
        scores2010["all"]["NMI"] = nmi
        scores2010["all"]["Paired-F"] = pf
        scores2010["all"]["F-B3"] = fb3

        msg = (
            "SemEval 2010 "
            f"V-M {v_m*100:.2f}  Paired-F {pf*100:.2f}  NMI {nmi*100:.2f}  F-B3 {fb3*100:.2f}  "
            f"(official: FScore {fscore*100:.2f}  V-Measure {v_measure_official*100:.2f})  "
            f"Macro-F1 {macro_f1_2010*100:.2f}  Micro-F1 {micro_f1_2010*100:.2f}"
        )
        msg += "\n" + WordSenseInductor._get_score_by_pos(scores2010)
        for pos in corr:
            msg += f"# senses correlation(p-value) {pos}: {corr[pos][0]*100:.2f}({corr[pos][1]*100:.2f})\n"
        logging.info(msg)
        if print_progress:
            print(msg)

        return scores2010["all"], scores2013["all"]


# ============================
# ここから「5回実行 + 平均まとめ」
# ============================

def _average_dicts(dicts):
    """dictの共通キーについて平均を取る（値はfloat想定）"""
    if not dicts:
        return {}
    common_keys = set(dicts[0].keys())
    for d in dicts[1:]:
        common_keys &= set(d.keys())
    avg = {}
    for k in sorted(common_keys):
        avg[k] = float(np.mean([d[k] for d in dicts]))
    return avg


def _print_one_run_summary(i, n, s2010_all, s2013_all):
    """各回の要点を短く出す"""
    # 2013
    fnmi = s2013_all.get("FNMI", 0.0)
    fbc = s2013_all.get("FBC", 0.0)
    f1 = (2 * fnmi * fbc / (fnmi + fbc)) if (fnmi + fbc) > 0 else 0.0
    avg13 = np.sqrt(fnmi * fbc) if fnmi > 0 and fbc > 0 else 0.0

    # 2010（欲しい4指標）
    vm = s2010_all.get("V-Measure", 0.0)
    pf = s2010_all.get("Paired-F", 0.0)
    nmi = s2010_all.get("NMI", 0.0)
    fb3 = s2010_all.get("F-B3", s2010_all.get("F-B3", 0.0))  # 念のため

    print("-" * 80)
    print(f"[RUN {i}/{n}] QUICK SUMMARY")
    print(f"  SemEval2013: FNMI={fnmi*100:.2f}  FBC={fbc*100:.2f}  F1={f1*100:.2f}  AVG={avg13*100:.2f}")
    print(f"  SemEval2010: V-M={vm*100:.2f}  PF={pf*100:.2f}  NMI={nmi*100:.2f}  F-B3={fb3*100:.2f}")
    print("-" * 80)


def run_n_times(n_runs: int, inductor: WordSenseInductor, wsisettings: WSISettings, base_seed: Optional[int]):
    results_2010 = []
    results_2013 = []

    for i in range(1, n_runs + 1):
        if base_seed is not None:
            seed_i = base_seed + i - 1
            random.seed(seed_i)
            np.random.seed(seed_i)

        print("\n" + "=" * 80)
        print(f"RUN {i}/{n_runs}")
        print("=" * 80)

        s2010_all, s2013_all = inductor.run(wsisettings, print_progress=True)

        results_2010.append(s2010_all)
        results_2013.append(s2013_all)

        _print_one_run_summary(i, n_runs, s2010_all, s2013_all)

    avg2010 = _average_dicts(results_2010)
    avg2013 = _average_dicts(results_2013)

    print("\n" + "#" * 80)
    print_all_runs_summary(results_2010, results_2013)
    print("\n" + "#" * 80)
    print("\n" + "#" * 80)

    print(f"FINAL SUMMARY (AVERAGE OVER {n_runs} RUNS)")
    print("#" * 80)

    print("\nSemEval 2010 (avg over runs):")
    for k, v in avg2010.items():
        print(f"  {k}: {v*100:.2f}")

    print("\nSemEval 2013 (avg over runs):")
    for k, v in avg2013.items():
        print(f"  {k}: {v*100:.2f}")

    return results_2010, results_2013, avg2010, avg2013


def _build_wsisettings_from_args(args) -> WSISettings:
    try:
        ws = WSISettings()
    except TypeError:
        ws = WSISettings(run_name=args.run_name, debug_dir=args.debug_dir)

    for name, value in [
        ("run_name", args.run_name),
        ("debug_dir", args.debug_dir),
        ("max_number_senses", args.max_number_senses),
        ("min_sense_instances", args.min_sense_instances),
        ("disable_tfidf", args.disable_tfidf),
    ]:
        if hasattr(ws, name) and value is not None:
            setattr(ws, name, value)

    return ws


def _build_slm_from_args(args) -> SLM:
    try:
        return SLM()
    except TypeError:
        try:
            return SLM(model_name=args.model_name)
        except TypeError:
            return SLM(args.model_name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_runs", type=int, default=5, help="number of runs")
    parser.add_argument("--seed", type=int, default=None, help="base seed (optional)")
    parser.add_argument("--model_name", type=str, default=None, help="optional model name for SLM")

    parser.add_argument("--run_name", type=str, default="run5", help="run name (used for debug outputs)")
    parser.add_argument("--debug_dir", type=str, default="./debug", help="debug output directory")

    parser.add_argument("--max_number_senses", type=int, default=None)
    parser.add_argument("--min_sense_instances", type=int, default=None)
    parser.add_argument("--disable_tfidf", action="store_true")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    lm = _build_slm_from_args(args)
    wsisettings = _build_wsisettings_from_args(args)
    inductor = WordSenseInductor(lm)

    run_n_times(args.n_runs, inductor, wsisettings, args.seed)


def print_all_runs_summary(results_2010, results_2013):
    print("\n" + "=" * 80)
    print("PER-RUN SUMMARY")
    print("=" * 80)

    header = (
        "RUN | "
        "2013_FNMI 2013_FBC 2013_F1 | "
        "2010_V-M 2010_PF 2010_NMI 2010_F-B3"
    )
    print(header)
    print("-" * len(header))

    for i, (r2010, r2013) in enumerate(zip(results_2010, results_2013), start=1):
        fnmi = r2013.get("FNMI", 0.0)
        fbc  = r2013.get("FBC", 0.0)
        f1_13 = (2 * fnmi * fbc / (fnmi + fbc)) if (fnmi + fbc) > 0 else 0.0

        vm  = r2010.get("V-Measure", 0.0)
        pf  = r2010.get("Paired-F", 0.0)
        nmi = r2010.get("NMI", 0.0)
        fb3 = r2010.get("F-B3", 0.0)

        print(
            f"{i:>3} | "
            f"{fnmi*100:7.2f} {fbc*100:7.2f} {f1_13*100:7.2f} | "
            f"{vm*100:7.2f} {pf*100:7.2f} {nmi*100:7.2f} {fb3*100:7.2f}"
        )


if __name__ == "__main__":
    main()


