"""
为多模态 LLM 构造 LoRA 微调数据集 (从 70% 段)
============================================
原则:
  - 训练集覆盖所有 7 个模块的题型 (按论文 §5.1, 全模块联合微调最贴近评估目标)
  - 视觉模块的 sample 是 (image_paths, prompt, response) 三元组
  - 文本模块的 sample 是 (prompt, response) 二元组
  - response 来自 ground truth 模板化 (S1/S1b/G3 自动生成),
    或来自教师 VLM 生成 (G1c/G2/S2 等需要 free-form 答案的模块)

输出:
  finetune/train_data.jsonl      # ShareGPT 格式, 兼容 LLaMA-Factory / Swift
"""
import os, json, random, argparse, sys
from typing import List, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.model_registry import LLMClient, MODEL_REGISTRY

random.seed(42)


# ============================================================
# 1) 自动生成 ground-truth response (模块化)
# ============================================================
def make_response_S1(answer: Dict) -> str:
    """S1 数值估算: 直接拼真值"""
    return (f"E_seg(kWh)={answer['gt_e_seg_kwh']:.4f}\n"
            f"EC_rate(kWh/km)={answer['gt_ec_rate']:.4f}\n"
            f"CO2(kg)={answer['gt_co2_kg']:.4f}")


def make_response_S1b(answer: Dict) -> str:
    """S1b 物理一致性: 真值 + 简短理由"""
    return (f"判断: {answer['label']}\n"
            f"依据: {answer.get('reasoning', '基于工况物理推理')}")


def make_response_G3a(answer: Dict) -> str:
    """G3a JSON: 拼真值"""
    exp = answer['expected_json']
    return json.dumps({
        "trip_id": exp.get('trip_id'),
        "E_seg_kwh": round(exp.get('E_seg_kwh', 0), 4),
        "EC_rate_kwh_per_km": round(exp.get('EC_rate_kwh_per_km', 0), 4),
        "CO2_kg": round(exp.get('CO2_kg', 0), 4),
        "driving_style": exp.get('driving_style', 'moderate'),
        "risk_level": "low",
        "confidence": 0.85,
    }, ensure_ascii=False)


def make_response_G3b(answer: Dict) -> str:
    """G3b Markdown 表格"""
    rows = answer['expected_data']
    s = answer['expected_summary']
    header = ("| 行程ID | 距离(m) | 时长(s) | 均速(km/h) | "
              "能耗率(kWh/km) | CO2(kg) | 道路类型 |\n"
              "|---|---|---|---|---|---|---|")
    body = "\n".join(
        f"| {r['trip_id']} | {r['distance_m']} | {r['duration_s']} | "
        f"{r['avg_speed']} | {r['ec_rate']} | {r['co2_kg']} | "
        f"{r['road_type']} |" for r in rows)
    summary = (f"| 合计/平均 | {s['total_distance_m']} | "
               f"{s['total_duration_s']} | {s['avg_speed']} | "
               f"{s['avg_ec_rate']} | {s['total_co2_kg']} | - |")
    return f"{header}\n{body}\n{summary}"


def make_response_S3_numerical(answer: Dict) -> str:
    """S3 T0..T5 同 S1"""
    return make_response_S1(answer)


def make_response_S3_conflict(answer: Dict) -> str:
    return (f"冲突判断: {answer['gt_label']}\n"
            f"最不可信模态: {answer['gt_attribution']}")


def make_response_G1ab(answer: Dict) -> str:
    """G1a/G1b: 真值简答"""
    a = answer['answer']
    if isinstance(a, (int, float)):
        return f"答案: {a}"
    return f"答案: {a}"


# ============================================================
# 2) 教师 VLM 生成 free-form response
# ============================================================
def teacher_generate_response(teacher: LLMClient,
                                question: Dict,
                                answer: Dict,
                                module: str,
                                needs_vision: bool) -> str:
    """对 G1c/G2a-d/S2 这种 free-form 模块, 让教师 VLM 生成高质量答案"""
    sys_prompt = (
        "你是电动公交碳核算领域的资深专家。请针对题目给出专业、完整、与"
        "参考真值一致的回答。回答应该具有可作为微调示例的高质量。")
    user = f"""【题目】
{question['prompt']}

【参考真值/数据 (用于校验你的回答, 不要在回答中提及)】
{json.dumps(answer, ensure_ascii=False, indent=2)}

请直接给出最终回答, 不要写"参考真值..."或其他元信息。"""

    images = question.get('image_paths', []) if needs_vision else None
    if images and not all(os.path.exists(p) for p in images):
        images = None
    return teacher.call(prompt=user, image_paths=images,
                         system_prompt=sys_prompt,
                         temperature=0.3, max_tokens=1024)


# ============================================================
# 3) 转换为 ShareGPT 多模态格式
# ============================================================
def to_sharegpt_sample(prompt: str, response: str,
                        image_paths: Optional[List[str]] = None) -> Dict:
    """
    LLaMA-Factory / Swift 兼容的多模态 ShareGPT 格式:
    {
      "messages": [
        {"role": "user", "content": "<image><image>...prompt"},
        {"role": "assistant", "content": "..."}
      ],
      "images": ["/abs/path1.png", "/abs/path2.png"]
    }
    """
    if image_paths:
        valid_paths = [p for p in image_paths if p and os.path.exists(p)]
        n_img = len(valid_paths)
        prefix = "<image>" * n_img
        return {
            "messages": [
                {"role": "user", "content": prefix + prompt},
                {"role": "assistant", "content": response},
            ],
            "images": valid_paths,
        }
    else:
        return {
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ],
        }


# ============================================================
# 4) 主流程: 遍历每个模块, 收集训练样本
# ============================================================
MODULE_TO_RESPONSE_FN = {
    "G1a": ('auto', make_response_G1ab),
    "G1b": ('auto', make_response_G1ab),
    "G1c": ('teacher', None),
    "G2a": ('teacher', None),
    "G2b": ('teacher', None),
    "G2c": ('teacher', None),
    "G2d": ('teacher', None),
    "G3a": ('auto', make_response_G3a),
    "G3b": ('auto', make_response_G3b),
    "S1":  ('auto', make_response_S1),
    "S1b": ('auto', make_response_S1b),
    "S2":  ('teacher', None),
    "S3_T0": ('auto', make_response_S3_numerical),
    "S3_T1": ('auto', make_response_S3_numerical),
    "S3_T2": ('auto', make_response_S3_numerical),
    "S3_T3": ('auto', make_response_S3_numerical),
    "S3_T4": ('auto', make_response_S3_numerical),
    "S3_T5": ('auto', make_response_S3_numerical),
    "S3_conflict": ('auto', make_response_S3_conflict),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--questions_dir', required=True,
                        help='训练池所有模块 *_questions.json 所在目录')
    parser.add_argument('--answers_dir', required=True,
                        help='对应的 *_answers.json 目录')
    parser.add_argument('--output_path', required=True,
                        help='train_data.jsonl 输出路径')
    parser.add_argument('--teacher_model', default='gpt-4o',
                        help='对 free-form 模块用于生成 response')
    parser.add_argument('--max_per_module', type=int, default=500,
                        help='每个模块最多取多少样本 (避免某模块占比过高)')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    teacher = None  # lazy init

    all_samples = []
    for module, (mode, response_fn) in MODULE_TO_RESPONSE_FN.items():
        q_path = os.path.join(args.questions_dir,
                               f'{module.lower()}_questions.json')
        a_path = os.path.join(args.answers_dir,
                               f'{module.lower()}_answers.json')
        if not (os.path.exists(q_path) and os.path.exists(a_path)):
            print(f"[跳过] {module}: 文件缺失 {q_path}")
            continue

        with open(q_path, encoding='utf-8') as f:
            questions = json.load(f)
        with open(a_path, encoding='utf-8') as f:
            answers = json.load(f)
        a_map = {a['question_id']: a for a in answers}

        # 限制规模
        if len(questions) > args.max_per_module:
            random.shuffle(questions)
            questions = questions[:args.max_per_module]

        from configs.module_routing import MODULE_INFO
        needs_vision = MODULE_INFO.get(module, {}).get('needs_vision', False)

        n_added = 0
        for q in questions:
            qid = q['question_id']
            ans = a_map.get(qid)
            if ans is None:
                continue

            if mode == 'auto':
                response = response_fn(ans)
            else:
                if teacher is None:
                    teacher = LLMClient(args.teacher_model)
                response = teacher_generate_response(
                    teacher, q, ans, module, needs_vision)

            sample = to_sharegpt_sample(
                prompt=q['prompt'],
                response=response,
                image_paths=q.get('image_paths') if needs_vision else None,
            )
            sample['_meta'] = {
                'module': module,
                'question_id': qid,
                'segment_id': q.get('segment_id'),
            }
            all_samples.append(sample)
            n_added += 1

        print(f"[{module}] 加入 {n_added} 个训练样本")

    random.shuffle(all_samples)
    with open(args.output_path, 'w', encoding='utf-8') as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')

    print(f"\n{'='*60}")
    print(f"训练集构造完成: {len(all_samples)} 样本 → {args.output_path}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
