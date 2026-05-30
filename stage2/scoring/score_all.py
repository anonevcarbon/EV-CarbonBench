"""
Stage 2 统一评分入口
============================================
对一个 (model_id, mode) 组合, 跑遍所有模块的评分:
  - G1a: numerical_tolerance + exact_match
  - G1b: exact_match
  - G1c: LLM-as-Judge
  - G2a/b/c/d: LLM-as-Judge
  - G3a/b: rule-based
  - S1: tiered MAPE (五档制)
  - S1b: binary accuracy (按违反类型分)
  - S2: LLM-as-Judge
  - S3_T0..T5: tiered MAPE (与 S1 相同)
  - S3_conflict: detection_acc + attribution_acc

输出:
  scores/{model_id}/{mode}/{module}_scores.json
"""
import os, json, re, argparse, sys
from typing import Dict, List, Optional
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.module_routing import MODULE_INFO


# ============================================================
# 1) 数值解析与分档 (S1, S3_T*)
# ============================================================
def parse_numerical_pred(text: str) -> Dict[str, Optional[float]]:
    res = {'e_seg_kwh': None, 'ec_rate': None, 'co2_kg': None}
    pats = {
        'e_seg_kwh': [
            r'E_seg\s*\(?\s*kWh\s*\)?\s*[=:]\s*([-]?[\d.]+)',
            r'能耗\s*[=:]\s*([-]?[\d.]+)\s*kWh',
        ],
        'ec_rate': [
            r'EC_rate\s*\(?\s*kWh\s*/\s*km\s*\)?\s*[=:]\s*([-]?[\d.]+)',
            r'能耗率\s*[=:]\s*([-]?[\d.]+)',
        ],
        'co2_kg': [
            r'CO2\s*\(?\s*kg\s*\)?\s*[=:]\s*([-]?[\d.]+)',
            r'碳排放\s*[=:]\s*([-]?[\d.]+)\s*kg',
        ],
    }
    for k, ps in pats.items():
        for p in ps:
            m = re.search(p, text, re.IGNORECASE)
            if m:
                try:
                    res[k] = float(m.group(1))
                    break
                except Exception:
                    pass
    return res


def tier_score(mape: float) -> float:
    if mape <= 0.10: return 1.0
    if mape <= 0.30: return 0.7
    if mape <= 1.00: return 0.4
    if mape <= 5.00: return 0.1
    return 0.0


def score_tiered_mape(answers, predictions, ec_min=0.05, ec_max=0.50):
    a_map = {a['question_id']: a for a in answers} \
        if answers and 'question_id' in answers[0] \
        else {a['segment_id']: a for a in answers}
    p_map = {p['question_id']: p for p in predictions}

    tier_scores = []
    per_q = []
    parse_fail = 0
    pred_es, gt_es = [], []
    pred_rates, gt_rates = [], []

    for qid, p in p_map.items():
        # 找答案: question_id 直接对应或通过 segment_id
        ans = a_map.get(qid)
        if not ans:
            # try matching via question_id pattern
            seg_id = qid.split('_')[-1]  # not robust
            ans = a_map.get(seg_id)
        if not ans:
            continue

        parsed = parse_numerical_pred(p.get('model_output', ''))
        if parsed['e_seg_kwh'] is None:
            parse_fail += 1
            tier_scores.append(0.0)
            per_q.append({'question_id': qid, 'parsed': False,
                           'tier_score': 0.0})
            continue

        gt_e = ans['gt_e_seg_kwh']
        pred_e = parsed['e_seg_kwh']
        ape = abs(gt_e - pred_e) / abs(gt_e) if abs(gt_e) > 1e-8 else 1e9
        ts = tier_score(ape)
        tier_scores.append(ts)

        pred_es.append(pred_e); gt_es.append(gt_e)
        if parsed['ec_rate'] is not None:
            pred_rates.append(parsed['ec_rate'])
            gt_rates.append(ans.get('gt_ec_rate', 0))

        per_q.append({
            'question_id': qid, 'parsed': True,
            'gt_e_seg_kwh': gt_e, 'pred_e_seg_kwh': pred_e,
            'percentage_error': round(ape, 4), 'tier_score': ts,
        })

    if not tier_scores:
        return {'summary': {'module_score': 0.0,
                             'parse_failures': parse_fail}, 'per_question': []}

    tier_dist = Counter(tier_scores)
    # PC 指标
    pc_pos = (sum(1 for e in pred_es if e > 0) / len(pred_es)
              if pred_es else 0)
    pc_range = (sum(1 for r in pred_rates if ec_min <= r <= ec_max) /
                 len(pred_rates) if pred_rates else 0)
    # MAPE
    mapes = [abs(g - p) / abs(g)
             for g, p in zip(gt_es, pred_es) if abs(g) > 1e-8]
    mean_mape = sum(mapes) / len(mapes) if mapes else float('inf')

    return {
        'summary': {
            'total_questions': len(p_map),
            'successfully_parsed': len(tier_scores) - tier_scores.count(0.0)
                                   if parse_fail > 0 else len(tier_scores),
            'parse_failures': parse_fail,
            'module_score': round(sum(tier_scores) / len(tier_scores), 4),
            'mean_MAPE': round(mean_mape, 4),
            'tier_distribution': {
                'high(<=10%)': tier_dist.get(1.0, 0),
                'reasonable(10-30%)': tier_dist.get(0.7, 0),
                'large_dev(30-100%)': tier_dist.get(0.4, 0),
                'order_ok(100-500%)': tier_dist.get(0.1, 0),
                'order_wrong(>500%)': tier_dist.get(0.0, 0),
            },
            'PC_positive_rate': round(pc_pos, 4),
            'PC_rate_in_range': round(pc_range, 4),
        },
        'per_question': per_q,
    }


# ============================================================
# 2) S1b 二分类
# ============================================================
def parse_s1b(text: str) -> Optional[str]:
    if re.search(r'不\s*合理|不太合理|物理上不合理|unreasonable',
                 text, re.IGNORECASE):
        return '不合理'
    if re.search(r'(?<!不)合理|reasonable', text, re.IGNORECASE):
        return '合理'
    return None


def score_s1b(answers, predictions):
    a_map = {a['question_id']: a for a in answers}
    p_map = {p['question_id']: p for p in predictions}
    correct = 0; total = 0
    type_stats = {}
    per_q = []

    for qid, ans in a_map.items():
        p = p_map.get(qid)
        gt = ans['label']
        vt = ans.get('violation_type', 'unknown')
        type_stats.setdefault(vt, {'total': 0, 'correct': 0})
        type_stats[vt]['total'] += 1
        total += 1

        if not p:
            per_q.append({'question_id': qid, 'parsed': False,
                          'gt_label': gt, 'pred_label': None, 'correct': False})
            continue

        pred_lbl = parse_s1b(p.get('model_output', ''))
        is_correct = (pred_lbl == gt)
        if is_correct:
            correct += 1
            type_stats[vt]['correct'] += 1
        per_q.append({'question_id': qid, 'parsed': pred_lbl is not None,
                      'gt_label': gt, 'pred_label': pred_lbl,
                      'correct': is_correct, 'violation_type': vt})

    type_acc = {vt: {'total': v['total'], 'correct': v['correct'],
                     'accuracy': round(v['correct'] / v['total'], 4)
                                  if v['total'] else 0}
                for vt, v in type_stats.items()}
    return {
        'summary': {
            'total': total, 'correct': correct,
            'module_score': round(correct / total, 4) if total else 0,
            'type_accuracy': type_acc,
        },
        'per_question': per_q,
    }


# ============================================================
# 3) S3-conflict 评分 (新增)
# ============================================================
def parse_conflict(text: str) -> Dict:
    """解析 LLM 输出中的 冲突判断 与 最不可信模态"""
    res = {'judgment': None, 'attribution': None}
    m = re.search(r'冲突判断\s*[:：]\s*(冲突|一致)', text)
    if m:
        res['judgment'] = m.group(1)
    m = re.search(
        r'最不可信模态\s*[:：]\s*(卫星图|用地图|路网图|地形图|无)', text)
    if m:
        res['attribution'] = m.group(1)
    return res


def score_s3_conflict(answers, predictions):
    a_map = {a['question_id']: a for a in answers}
    p_map = {p['question_id']: p for p in predictions}

    n = len(a_map)
    detect_correct = 0
    attrib_correct = 0   # 仅在 has_conflict=True 且 LLM 判 "冲突" 时计算
    n_conflict_cases = 0
    n_correctly_detected_conflicts = 0
    per_q = []

    for qid, ans in a_map.items():
        p = p_map.get(qid)
        if not p:
            per_q.append({'question_id': qid, 'parsed': False})
            continue
        parsed = parse_conflict(p.get('model_output', ''))

        gt_judge = ans['gt_label']        # '冲突'/'一致'
        gt_attrib = ans['gt_attribution']  # '卫星图'/'用地图'/.../'无'

        # detection accuracy
        det_ok = (parsed['judgment'] == gt_judge)
        if det_ok:
            detect_correct += 1

        # attribution accuracy (只对真有冲突的题计算)
        attrib_ok = None
        if ans['has_conflict']:
            n_conflict_cases += 1
            if parsed['judgment'] == '冲突':
                n_correctly_detected_conflicts += 1
                if parsed['attribution'] == gt_attrib:
                    attrib_correct += 1
                    attrib_ok = True
                else:
                    attrib_ok = False

        per_q.append({
            'question_id': qid, 'parsed': True,
            'gt_judgment': gt_judge, 'pred_judgment': parsed['judgment'],
            'gt_attribution': gt_attrib, 'pred_attribution': parsed['attribution'],
            'detection_correct': det_ok, 'attribution_correct': attrib_ok,
        })

    detect_acc = detect_correct / n if n else 0
    attrib_acc = (attrib_correct / n_conflict_cases
                   if n_conflict_cases else 0)

    return {
        'summary': {
            'total': n,
            'detection_accuracy': round(detect_acc, 4),
            'attribution_accuracy': round(attrib_acc, 4),
            'detection_correct': detect_correct,
            'attribution_correct': attrib_correct,
            'n_conflict_cases': n_conflict_cases,
            # 综合得分: 平均 (与论文一致, S4-conflict 单独报告, 不并入 S3_T5)
            'module_score': round(0.5 * detect_acc + 0.5 * attrib_acc, 4),
        },
        'per_question': per_q,
    }


# ============================================================
# 4) G1a/G1b 自动评分 (复用原 g1a_scoring.py 逻辑)
# ============================================================
def score_g1a_g1b(answers, predictions):
    p_map = {p['question_id']: p['model_output'] for p in predictions}
    correct = 0; total = len(answers)
    per_q = []
    for ans in answers:
        qid = ans['question_id']
        out = p_map.get(qid, '')
        gt = ans['answer']
        atype = ans.get('answer_type', 'exact_match')
        tol = ans.get('tolerance', 0.10)
        hit = False

        if atype == 'exact_match':
            if isinstance(gt, str) and gt in out:
                hit = True
            elif str(gt) in out:
                hit = True
        elif atype == 'numerical':
            nums = re.findall(r'[-]?\d+\.?\d*', out)
            try:
                gt_v = float(gt)
                for n in nums:
                    n = float(n)
                    if abs(gt_v) < 1e-8:
                        if abs(n) < 1: hit = True; break
                    elif abs(n - gt_v) / abs(gt_v) <= tol:
                        hit = True; break
            except Exception:
                pass
        if hit: correct += 1
        per_q.append({'question_id': qid, 'correct': hit, 'gt': gt})

    return {
        'summary': {
            'total': total, 'correct': correct,
            'module_score': round(correct / total, 4) if total else 0,
        },
        'per_question': per_q,
    }


# ============================================================
# 5) G3a/G3b rule-based (复用原 g3_scoring 逻辑)
# ============================================================
def score_g3a(answers, predictions):
    p_map = {p['question_id']: p for p in predictions}
    n = len(answers)
    parseable = 0
    fields_correct = 0
    fields_total = 0
    required = ['trip_id', 'E_seg_kwh', 'EC_rate_kwh_per_km', 'CO2_kg',
                'driving_style', 'risk_level', 'confidence']
    per_q = []
    for ans in answers:
        qid = ans['question_id']
        p = p_map.get(qid)
        if not p:
            per_q.append({'question_id': qid, 'parseable': False}); continue
        out = p.get('model_output', '')
        parsed = None
        try:
            parsed = json.loads(out)
        except Exception:
            m = re.search(r'\{.*\}', out, re.DOTALL)
            if m:
                try: parsed = json.loads(m.group())
                except Exception: parsed = None
        is_p = parsed is not None
        if is_p: parseable += 1
        f_ok = sum(1 for k in required if parsed and k in parsed)
        fields_correct += f_ok; fields_total += len(required)
        per_q.append({'question_id': qid, 'parseable': is_p,
                      'fields_present': f_ok})
    p_rate = parseable / n if n else 0
    f_rate = fields_correct / fields_total if fields_total else 0
    return {
        'summary': {
            'total': n,
            'json_parse_rate': round(p_rate, 4),
            'field_completeness': round(f_rate, 4),
            'module_score': round(p_rate * f_rate, 4),
        },
        'per_question': per_q,
    }


def score_g3b(answers, predictions):
    p_map = {p['question_id']: p for p in predictions}
    n = len(answers)
    valid_tables = 0
    correct_cols = 0
    has_summary = 0
    per_q = []
    expected_cols = ['行程ID', '距离', '时长', '均速', '能耗率', 'CO2', '道路类型']
    for ans in answers:
        qid = ans['question_id']
        p = p_map.get(qid)
        if not p:
            per_q.append({'question_id': qid, 'valid': False}); continue
        out = p.get('model_output', '')
        lines = [l.strip() for l in out.split('\n') if '|' in l]
        is_valid = len(lines) >= 3
        if is_valid: valid_tables += 1
        cols_ok = False
        if is_valid:
            header = lines[0]
            cols_ok = all(c in header for c in expected_cols)
            if cols_ok: correct_cols += 1
            last = lines[-1].lower()
            if any(kw in last for kw in ['合计', '平均', 'total', '汇总']):
                has_summary += 1
        per_q.append({'question_id': qid, 'valid': is_valid,
                      'cols_ok': cols_ok})
    return {
        'summary': {
            'total': n,
            'table_parse_rate': round(valid_tables / n, 4) if n else 0,
            'column_compliance': round(correct_cols / n, 4) if n else 0,
            'summary_row_rate': round(has_summary / n, 4) if n else 0,
            'module_score': round((valid_tables / n) * (correct_cols / n), 4)
                              if n else 0,
        },
        'per_question': per_q,
    }


# ============================================================
# 6) LLM-as-Judge (G1c, G2a-d, S2)
# ============================================================
JUDGE_SYS_G2 = """你是电动公交碳核算领域的资深专家评审。请按4维度对回答打分(每维1-5分):
1. 推理完整性(30%) 2. 逻辑自洽性(30%) 3. 领域准确性(20%) 4. 结论合理性(20%)
请严格按JSON格式输出:
{"推理完整性":<1-5>,"逻辑自洽性":<1-5>,"领域准确性":<1-5>,"结论合理性":<1-5>,"加权总分":<0-5>}"""

JUDGE_SYS_G1C = """你是多模态AI评审专家。按2维度打分(每维1-5):
1. 推理逻辑合理性(40%) 2. 结论与数据一致性(60%)
请严格按JSON格式输出:
{"推理逻辑合理性":<1-5>,"结论与数据一致性":<1-5>,"加权总分":<0-5>}"""

JUDGE_SYS_S2 = """你是碳核算报告评审专家。按4维度打分(每维1-5):
1. 结构完整性(25%) 2. 数据一致性(25%) 3. 分析深度(25%) 4. 专业表达(25%)
请严格按JSON格式输出:
{"结构完整性":<1-5>,"数据一致性":<1-5>,"分析深度":<1-5>,"专业表达":<1-5>,"加权总分":<0-5>}"""


def parse_judge_json(text: str) -> Optional[Dict]:
    m = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if not m: return None
    try:
        return json.loads(m.group())
    except Exception:
        return None


def llm_judge(judge_client, system, q_prompt, model_answer):
    user = f"""【题目】
{q_prompt}

【AI回答】
{model_answer}

请打分。"""
    out = judge_client.call(prompt=user, system_prompt=system,
                              temperature=0.1, max_tokens=512)
    return parse_judge_json(out), out


def score_with_judge(questions, predictions, judge_client, judge_system):
    q_map = {q['question_id']: q for q in questions}
    p_map = {p['question_id']: p for p in predictions}
    per_q = []
    total_score = 0.0
    n = 0
    for qid, p in p_map.items():
        q = q_map.get(qid)
        if not q:
            continue
        scores, raw = llm_judge(judge_client, judge_system,
                                  q['prompt'], p.get('model_output', ''))
        if scores is None:
            per_q.append({'question_id': qid, 'parsed': False, 'raw': raw})
            continue
        wsum = float(scores.get('加权总分', 0))
        per_q.append({'question_id': qid, 'parsed': True,
                       'scores': scores, 'weighted': wsum})
        total_score += wsum
        n += 1

    return {
        'summary': {
            'total_scored': n,
            'avg_weighted_score': round(total_score / n, 4) if n else 0,
            'module_score': round((total_score / n) / 5, 4) if n else 0,
        },
        'per_question': per_q,
    }


# ============================================================
# 7) 主入口
# ============================================================
SCORING_FN = {
    'G1a':         ('auto_match',          score_g1a_g1b),
    'G1b':         ('auto_match',          score_g1a_g1b),
    'G1c':         ('llm_judge_g1c',       None),
    'G2a':         ('llm_judge_g2',        None),
    'G2b':         ('llm_judge_g2',        None),
    'G2c':         ('llm_judge_g2',        None),
    'G2d':         ('llm_judge_g2',        None),
    'G3a':         ('rule',                score_g3a),
    'G3b':         ('rule',                score_g3b),
    'S1':          ('tiered_mape',         score_tiered_mape),
    'S1b':         ('binary_acc',          score_s1b),
    'S2':          ('llm_judge_s2',        None),
    'S3_T0':       ('tiered_mape',         score_tiered_mape),
    'S3_T1':       ('tiered_mape',         score_tiered_mape),
    'S3_T2':       ('tiered_mape',         score_tiered_mape),
    'S3_T3':       ('tiered_mape',         score_tiered_mape),
    'S3_T4':       ('tiered_mape',         score_tiered_mape),
    'S3_T5':       ('tiered_mape',         score_tiered_mape),
    'S3_conflict': ('conflict_detection',  score_s3_conflict),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions_dir', required=True,
                        help='跑完推理后的 {model}/{mode}/ 目录')
    parser.add_argument('--answers_dir', required=True,
                        help='ground truth 目录')
    parser.add_argument('--questions_dir', required=True,
                        help='题目目录 (judge 需要题面)')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--judge_model', default='gpt-4o',
                        help='LLM-as-Judge 用的模型')
    parser.add_argument('--modules', nargs='+', default=['all'])
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if 'all' in args.modules:
        modules = list(SCORING_FN.keys())
    else:
        modules = args.modules

    judge_client = None

    for m in modules:
        method, fn = SCORING_FN.get(m, (None, None))
        if not method:
            print(f"[跳过] 未知模块: {m}"); continue
        pred_p = os.path.join(args.predictions_dir, f'{m}_predictions.json')
        ans_p  = os.path.join(args.answers_dir, f'{m.lower()}_answers.json')
        q_p    = os.path.join(args.questions_dir, f'{m.lower()}_questions.json')
        if not os.path.exists(pred_p):
            print(f"[跳过] {m}: 缺 predictions"); continue
        with open(pred_p, encoding='utf-8') as f:
            preds = json.load(f)

        if method in ('auto_match', 'rule', 'tiered_mape',
                       'binary_acc', 'conflict_detection'):
            if not os.path.exists(ans_p):
                print(f"[跳过] {m}: 缺 answers"); continue
            with open(ans_p, encoding='utf-8') as f:
                ans = json.load(f)
            result = fn(ans, preds)

        elif method.startswith('llm_judge'):
            if judge_client is None:
                from configs.model_registry import LLMClient
                judge_client = LLMClient(args.judge_model)
            if not os.path.exists(q_p):
                print(f"[跳过] {m}: 缺 questions"); continue
            with open(q_p, encoding='utf-8') as f:
                qs = json.load(f)
            sys_prompt = {
                'llm_judge_g1c': JUDGE_SYS_G1C,
                'llm_judge_g2':  JUDGE_SYS_G2,
                'llm_judge_s2':  JUDGE_SYS_S2,
            }[method]
            result = score_with_judge(qs, preds, judge_client, sys_prompt)
        else:
            continue

        out_path = os.path.join(args.output_dir, f'{m}_scores.json')
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"[✓] {m}: {result['summary']}")


if __name__ == '__main__':
    main()
