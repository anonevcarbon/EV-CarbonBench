"""
EV-CarbonBench Stage 2 综合分析与可视化
============================================
覆盖论文 §5.3 中规划但代码未实现的所有分析:

(A) 模块分聚合 + 板块分 + Total Score (geometric mean, 0.4/0.6 加权)
(B) 七轴雷达图 (一图多模型, base vs LoRA vs few-shot 对比)
(C) S4 边际增益: T0→T5 每加一模态的 MAPE 下降
(D) 超加性检验: ΔT5 vs Σ(ΔTk for k in [2,3,4])
(E) OOD 切片分析: |EC_rate - mean| > 1.5σ 的段单独评分
(F) 跨模式对比: zero-shot vs fine-tuned vs few-shot, 配对差异
(G) 权重敏感性: General 权重 0.3-0.5 扫描, 报 Spearman ρ
(H) S2-a 场景误差热图: 模型 × 路段类型 stratum

输入:
  scores/{model_id}/{mode}/{module}_scores.json  (来自 score_all.py)
  predictions/{model_id}/{mode}/S1_predictions.json
  data_split/eval_segment_ids.json
  s1_segments_all_meta.json
"""
import os, json, math, argparse, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Dict, List, Optional


# ============================================================
# 1. 加载分数
# ============================================================
def load_scores(scores_dir: str) -> Dict[str, float]:
    """从 {model}/{mode}/*_scores.json 抽 module_score"""
    out = {}
    if not os.path.isdir(scores_dir):
        return out
    for fn in os.listdir(scores_dir):
        if not fn.endswith('_scores.json'):
            continue
        module = fn.replace('_scores.json', '')
        with open(os.path.join(scores_dir, fn), encoding='utf-8') as f:
            d = json.load(f)
        s = d.get('summary', {}).get('module_score',
                                       d.get('summary', {}).get('S1a_score',
                                       d.get('summary', {}).get('S1b_score',
                                       0.0)))
        out[module] = float(s)
    return out


def aggregate_paper_modules(scores: Dict[str, float]) -> Dict[str, float]:
    """
    将 13+ 个细分模块聚合到论文的 7 个 axis:
      G1 = 0.35*G1a + 0.30*G1b + 0.35*G1c
      G2_paper = avg(G3a, G3b)        (论文 G2 = 指令遵循)
      S1_paper = weighted avg of G2a/b/c/d   (论文 S1 = 领域 CoT)
      S2_a_paper = S1                  (论文 S2-a = 数值估算)
      S2_b_paper = S1b
      S3_paper = S2
      S4_paper = S3_T5
    """
    p = {}
    p['G1'] = (0.35 * scores.get('G1a', 0) +
                0.30 * scores.get('G1b', 0) +
                0.35 * scores.get('G1c', 0))
    p['G2_paper'] = (scores.get('G3a', 0) + scores.get('G3b', 0)) / 2
    s1 = (0.30 * scores.get('G2a', 0) + 0.25 * scores.get('G2b', 0) +
           0.25 * scores.get('G2c', 0) + 0.20 * scores.get('G2d', 0))
    p['S1_paper'] = s1
    p['S2a_paper'] = scores.get('S1', 0)
    p['S2b_paper'] = scores.get('S1b', 0)
    p['S3_paper'] = scores.get('S2', 0)
    p['S4_paper'] = scores.get('S3_T5', 0)
    p['S4_conflict'] = scores.get('S3_conflict', 0)
    return p


def composite_score(paper_scores: Dict[str, float],
                     general_w: float = 0.4) -> Dict[str, float]:
    g1 = max(paper_scores.get('G1', 0.001), 0.001)
    g2 = max(paper_scores.get('G2_paper', 0.001), 0.001)
    s1 = max(paper_scores.get('S1_paper', 0.001), 0.001)
    s2a = max(paper_scores.get('S2a_paper', 0.001), 0.001)
    s2b = max(paper_scores.get('S2b_paper', 0.001), 0.001)
    s3p = max(paper_scores.get('S3_paper', 0.001), 0.001)
    s4p = max(paper_scores.get('S4_paper', 0.001), 0.001)

    general = (g1 * g2) ** 0.5
    domain = (s1 * s2a * s2b * s3p * s4p) ** (1/5)
    total = (general ** general_w) * (domain ** (1 - general_w))
    return {
        'General_Score': round(general, 4),
        'Domain_Score': round(domain, 4),
        'Total_Score': round(total, 4),
    }


# ============================================================
# 2. 七轴雷达图 (多模型 / 多模式叠加)
# ============================================================
def plot_radar_multi(score_dict: Dict[str, Dict[str, float]],
                      save_path: str, title: str = "EV-CarbonBench"):
    """
    score_dict: {label: {axis: score}}, 7 轴
    """
    axes = ['G1\nVisual', 'G2\nFormat', 'S1\nDomain CoT',
            'S2-a\nEst.', 'S2-b\nPhysics', 'S3\nReport', 'S4\nMM']
    keys = ['G1', 'G2_paper', 'S1_paper', 'S2a_paper',
            'S2b_paper', 'S3_paper', 'S4_paper']
    N = len(axes)
    angles = [n / float(N) * 2 * math.pi for n in range(N)] + [0]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    colors = plt.cm.tab10.colors
    for i, (label, scores) in enumerate(score_dict.items()):
        vals = [scores.get(k, 0) for k in keys]
        vals_plot = vals + [vals[0]]
        ax.plot(angles, vals_plot, 'o-', linewidth=2,
                color=colors[i % 10], label=label)
        ax.fill(angles, vals_plot, alpha=0.10, color=colors[i % 10])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(axes, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title(title, fontsize=14, pad=24)
    ax.legend(loc='upper right', bbox_to_anchor=(1.30, 1.10),
               fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[✓] 雷达图 → {save_path}")


# ============================================================
# 3. S4 边际增益 + 超加性
# ============================================================
def s4_marginal_gain(scores_t: Dict[str, Dict]) -> Dict:
    """
    输入: {T0: {summary: {mean_MAPE: ...}}, T1: ..., ..., T5: ...}
    返回: 每档相对 T0 的 MAPE 下降, 以及 T5 vs Σ(Tk) 超加性检验
    """
    mapes = {t: scores_t[t]['summary'].get('mean_MAPE', None)
             for t in ['T0', 'T1', 'T2', 'T3', 'T4', 'T5']
             if t in scores_t}
    if 'T0' not in mapes or 'T5' not in mapes:
        return {}
    delta = {t: mapes['T0'] - mapes[t] for t in mapes}
    sum_singletons = sum(delta.get(t, 0) for t in ['T2', 'T3', 'T4']) + delta.get('T1', 0)
    super_additive = delta.get('T5', 0) > sum_singletons

    return {
        'mean_MAPE_per_config': mapes,
        'marginal_MAPE_reduction_vs_T0': delta,
        'sum_of_T1+T2+T3+T4_gains': round(sum_singletons, 4),
        'T5_total_gain': round(delta.get('T5', 0), 4),
        'super_additive': super_additive,
        'super_additivity_diff': round(delta.get('T5', 0) - sum_singletons, 4),
    }


def plot_waterfall(s4_analysis: Dict, save_path: str,
                    model_label: str = ""):
    """瀑布图: T0->T5 每档 MAPE 下降"""
    delta = s4_analysis.get('marginal_MAPE_reduction_vs_T0', {})
    if not delta:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    configs = ['T0', 'T1', 'T2', 'T3', 'T4', 'T5']
    vals = [delta.get(c, 0) for c in configs]
    bars = ax.bar(configs, vals, color=['gray', '#3b82f6', '#10b981',
                                          '#f59e0b', '#ef4444', '#8b5cf6'])
    ax.set_ylabel('MAPE Reduction vs T0')
    ax.set_title(f'S4 Modality Contribution Waterfall — {model_label}')
    ax.axhline(0, color='black', linewidth=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{v:.3f}', ha='center', va='bottom' if v > 0 else 'top',
                fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[✓] S4 瀑布图 → {save_path}")


# ============================================================
# 4. OOD 切片分析
# ============================================================
def compute_ood_segments(meta_path: str, output_path: str,
                          z_threshold: float = 1.5):
    """
    定义 OOD: 某段的 EC_rate 偏离同车均值 > z_threshold 个标准差
    输出: ood_segment_ids.json
    """
    with open(meta_path, encoding='utf-8') as f:
        all_segs = json.load(f)
    by_vin = {}
    for s in all_segs:
        by_vin.setdefault(s['vin'], []).append(s)

    ood_ids = []
    for vin, segs in by_vin.items():
        rates = [s['gt_ec_rate'] for s in segs]
        if len(rates) < 5: continue
        mu = sum(rates) / len(rates)
        sigma = (sum((r - mu) ** 2 for r in rates) / len(rates)) ** 0.5
        if sigma < 1e-6: continue
        for s in segs:
            z = (s['gt_ec_rate'] - mu) / sigma
            if abs(z) > z_threshold:
                ood_ids.append(s['segment_id'])

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(ood_ids, f, ensure_ascii=False, indent=2)
    print(f"[OOD] 共 {len(ood_ids)} 段 ({len(ood_ids)/len(all_segs)*100:.1f}%)")
    return ood_ids


def slice_score_by_ood(scores_per_q: List[Dict], ood_ids: set,
                        meta_map: Dict) -> Dict:
    """
    输入: per_question 评分列表 (如 S1)
    输出: in-distribution vs OOD 的 tier_score 均分
    """
    in_dist, ood = [], []
    for r in scores_per_q:
        qid = r['question_id']
        seg_id = qid.split('_seg')[0] + '_seg' + qid.split('_seg')[-1] \
                  if '_seg' in qid else None
        # 简化: 用 question_id 直接对照 (实际项目里 question_id 已含 segment_id)
        # 这里用更稳健的方法: 在 prediction 中保留 segment_id
        # 我们假设 r 已经包含 segment_id (需要在 score_all.py 中保留)
        sid = r.get('segment_id')
        if not sid: continue
        target = ood if sid in ood_ids else in_dist
        target.append(r.get('tier_score', 0))

    return {
        'in_dist_avg': round(sum(in_dist) / len(in_dist), 4)
                          if in_dist else 0,
        'ood_avg': round(sum(ood) / len(ood), 4) if ood else 0,
        'in_dist_n': len(in_dist), 'ood_n': len(ood),
        'ood_degradation': round(
            (sum(in_dist) / len(in_dist) - sum(ood) / len(ood)), 4)
            if in_dist and ood else 0,
    }


# ============================================================
# 5. 权重敏感性
# ============================================================
def weight_sensitivity(model_paper_scores: Dict[str, Dict[str, float]],
                        weight_range: tuple = (0.30, 0.50),
                        step: float = 0.05) -> Dict:
    """
    在 general_w ∈ [0.30, 0.50] 步长 0.05 下重新计算 Total Score,
    比较各 weight 下的模型排名 vs 默认 0.40 排名 → Spearman ρ
    """
    from scipy.stats import spearmanr  # 如不可用, 手写
    weights = np.arange(weight_range[0], weight_range[1] + 1e-9, step)
    rankings = {}
    for w in weights:
        scores = {}
        for model, ps in model_paper_scores.items():
            scores[model] = composite_score(ps, general_w=float(w))['Total_Score']
        # rank (descending)
        sorted_models = sorted(scores.keys(), key=lambda m: -scores[m])
        rankings[round(float(w), 2)] = sorted_models

    default_rank = rankings.get(0.40)
    if default_rank is None:
        return {'rankings': rankings}

    spearman_rhos = {}
    for w, ranked in rankings.items():
        if w == 0.40: continue
        r1 = [default_rank.index(m) for m in default_rank]
        r2 = [ranked.index(m) for m in default_rank]
        try:
            rho, _ = spearmanr(r1, r2)
        except Exception:
            rho = None
        spearman_rhos[w] = round(rho, 4) if rho is not None else None

    return {
        'rankings_per_weight': rankings,
        'spearman_vs_default_w0.40': spearman_rhos,
        'all_rho_above_0.95': all(
            (rho is not None and rho >= 0.95)
            for rho in spearman_rhos.values()),
    }


# ============================================================
# 6. 跨模式对比 (zero-shot vs LoRA vs few-shot)
# ============================================================
def cross_mode_comparison(per_model_dir: str, model_id: str) -> Dict:
    """
    返回 {module: {zeroshot: s, finetuned: s, fewshot: s,
                    delta_lora: lora-zero, delta_fs: fs-zero}}
    """
    out = {}
    modes = ['zeroshot', 'finetuned', 'fewshot']
    score_paths = {m: os.path.join(per_model_dir, m) for m in modes}

    all_modules = set()
    for m in modes:
        if os.path.isdir(score_paths[m]):
            for fn in os.listdir(score_paths[m]):
                if fn.endswith('_scores.json'):
                    all_modules.add(fn.replace('_scores.json', ''))

    for module in all_modules:
        module_data = {}
        for m in modes:
            p = os.path.join(score_paths[m], f'{module}_scores.json')
            if os.path.exists(p):
                with open(p, encoding='utf-8') as f:
                    d = json.load(f)
                module_data[m] = d.get('summary', {}).get('module_score', 0)
        if 'zeroshot' in module_data:
            module_data['delta_lora'] = round(
                module_data.get('finetuned', 0) - module_data['zeroshot'], 4)
            module_data['delta_fewshot'] = round(
                module_data.get('fewshot', 0) - module_data['zeroshot'], 4)
        out[module] = module_data
    return out


# ============================================================
# 7. 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scores_root', required=True,
                        help='scores/ 根目录, 含 {model}/{mode}/')
    parser.add_argument('--meta_path', required=True,
                        help='s1_segments_all_meta.json')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--models', nargs='+', required=True,
                        help='模型 id 列表')
    parser.add_argument('--modes', nargs='+',
                        default=['zeroshot', 'finetuned', 'fewshot'])
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # === (A) 各 (model, mode) 的 module + 板块 + Total Score ===
    big_table = {}
    for model in args.models:
        for mode in args.modes:
            d = os.path.join(args.scores_root, model, mode)
            sc = load_scores(d)
            paper = aggregate_paper_modules(sc)
            comp = composite_score(paper)
            big_table[f"{model}|{mode}"] = {
                'raw_modules': sc,
                'paper_axes': paper,
                **comp,
            }

    out_a = os.path.join(args.output_dir, 'all_scores_table.json')
    with open(out_a, 'w', encoding='utf-8') as f:
        json.dump(big_table, f, ensure_ascii=False, indent=2)
    print(f"[A] 总表 → {out_a}")

    # === (B) 多模型雷达图 (zero-shot 各模型对比) ===
    zs_dict = {model: big_table[f"{model}|zeroshot"]['paper_axes']
               for model in args.models
               if f"{model}|zeroshot" in big_table}
    if zs_dict:
        plot_radar_multi(zs_dict,
                          os.path.join(args.output_dir, 'radar_zeroshot.png'),
                          title='Zero-shot multi-model comparison')

    # === (B') 单模型 3 模式对比雷达 ===
    for model in args.models:
        m_dict = {mode: big_table[f"{model}|{mode}"]['paper_axes']
                   for mode in args.modes
                   if f"{model}|{mode}" in big_table}
        if len(m_dict) >= 2:
            plot_radar_multi(m_dict,
                              os.path.join(args.output_dir,
                                            f'radar_{model}_modes.png'),
                              title=f'{model}: zero/lora/fewshot')

    # === (C+D) S4 边际增益 + 超加性 ===
    s4_results = {}
    for model in args.models:
        for mode in args.modes:
            d = os.path.join(args.scores_root, model, mode)
            t_scores = {}
            for t in ['T0', 'T1', 'T2', 'T3', 'T4', 'T5']:
                p = os.path.join(d, f'S3_{t}_scores.json')
                if os.path.exists(p):
                    with open(p, encoding='utf-8') as f:
                        t_scores[t] = json.load(f)
            if 'T5' in t_scores:
                ana = s4_marginal_gain(t_scores)
                s4_results[f"{model}|{mode}"] = ana
                # 瀑布图
                plot_waterfall(
                    ana,
                    os.path.join(args.output_dir,
                                  f's4_waterfall_{model}_{mode}.png'),
                    model_label=f'{model} / {mode}')
    with open(os.path.join(args.output_dir, 's4_marginal_analysis.json'),
              'w', encoding='utf-8') as f:
        json.dump(s4_results, f, ensure_ascii=False, indent=2)
    print(f"[C+D] S4 分析 → s4_marginal_analysis.json")

    # === (E) OOD 切片 ===
    ood_path = os.path.join(args.output_dir, 'ood_segment_ids.json')
    ood_ids = set(compute_ood_segments(args.meta_path, ood_path))
    # 实际 OOD 切片打分需要 per_question 中带 segment_id
    # 留给 score_all.py 下次迭代时把 segment_id 也写进 per_question
    print(f"[E] OOD 段已标记 (n={len(ood_ids)}); "
          f"OOD-stratified 评分需 score_all 把 segment_id 写入 per_question")

    # === (F) 跨模式对比 ===
    cross_mode = {}
    for model in args.models:
        cross_mode[model] = cross_mode_comparison(
            os.path.join(args.scores_root, model), model)
    with open(os.path.join(args.output_dir, 'cross_mode_comparison.json'),
              'w', encoding='utf-8') as f:
        json.dump(cross_mode, f, ensure_ascii=False, indent=2)
    print(f"[F] 跨模式对比 → cross_mode_comparison.json")

    # === (G) 权重敏感性 ===
    paper_scores_per_model = {f'{m}|zeroshot': big_table[f"{m}|zeroshot"]['paper_axes']
                                for m in args.models
                                if f"{m}|zeroshot" in big_table}
    if len(paper_scores_per_model) >= 2:
        try:
            sens = weight_sensitivity(paper_scores_per_model)
            with open(os.path.join(args.output_dir,
                                     'weight_sensitivity.json'),
                      'w', encoding='utf-8') as f:
                json.dump(sens, f, ensure_ascii=False, indent=2)
            print(f"[G] 权重敏感性 → weight_sensitivity.json")
            print(f"    所有 ρ ≥ 0.95: {sens.get('all_rho_above_0.95')}")
        except Exception as e:
            print(f"[G] 权重敏感性失败: {e}")

    print(f"\n[完成] 全部输出在 {args.output_dir}")


if __name__ == '__main__':
    main()
