"""
Few-shot CoT 构造器
============================================
对每个模块, 从 70% 训练池中抽 K 个示例, 为每个示例:
  1) 准备 ground truth 答案
  2) 由"教师 VLM" (例如 GPT-4o) 对该题生成 CoT 推理链
       - 视觉模块 (G1/S3-T2~T5): 教师同时看图, 把视觉观察转写成文字描述 + 推理
       - 文本模块 (G2/S1/S2 etc): 教师直接生成推理链
  3) 把 (输入 + CoT 推理 + 答案) 作为示例拼到目标题前

设计要点:
  - 示例的 CoT 是 "[图像观察→工程推理→答案]" 三段式
  - 视觉模块的示例: 图像信息文本化进 CoT, 但目标题仍然喂真实图像
    这是论文 §5.1 中"few-shot CoT with domain exemplars"的标准做法 [Wang et al., 2023]
  - 示例选择: 同模块内分层抽样 (同 vin 不同 trip / 同时段不同道路 等)

输出:
  fewshot/{module}_fewshot_examples.json   # 每模块 K=3 个示例
  fewshot/{module}_questions_fewshot.json  # 每题 prompt 前置示例后的版本
"""
import os, json, random, argparse, sys
from typing import List, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.model_registry import LLMClient
from configs.module_routing import MODULE_INFO

random.seed(42)

# ============================================================
# 教师 VLM 生成 CoT 的 system prompt
# ============================================================
TEACHER_COT_SYSTEM = {
    "vision": """你是电动公交能耗与碳核算领域的资深工程师,
也是一位优秀的教学者。请针对给定的题目和真实答案, 生成一段
"image-to-text → 工程推理 → 结论" 的三段式思维链:

第一段【图像观察】: 简明列出从每张图能观察到的关键信息(120字以内/张图);
第二段【工程推理】: 基于观察到的信息和数值数据, 用 2-4 步领域推理推出答案;
第三段【最终答案】: 给出与真实答案一致的最终输出。

注意: 你的 CoT 将作为 few-shot 示例展示给学生模型, 因此:
- 每一步推理必须有明确的物理/工程依据 (不要写"我猜测...")
- 数值需要简单换算可复现
- 不要透露"这是参考答案"这类元信息""",

    "text": """你是电动公交能耗与碳核算领域的资深工程师,
也是一位优秀的教学者。请针对给定的题目和真实答案, 生成一段
"工况分析 → 工程推理 → 结论" 的两段式思维链:

第一段【工况分析】: 提取题目中的关键工况指标 (车速、加速度、坡度、
温度、道路类型等) 并指出它们对能耗的预期方向影响;
第二段【工程推理 + 最终答案】: 用 2-4 步领域推理得出答案, 给出与真实
答案一致的最终输出。

注意: 你的 CoT 将作为 few-shot 示例展示给学生模型。
- 每一步推理必须有明确的物理/工程依据
- 不要透露"这是参考答案"这类元信息"""
}


def build_teacher_prompt(question: Dict, answer: Dict,
                          module_name: str) -> str:
    """构造给教师 VLM 的 prompt (附上真值, 让其生成可复现的 CoT)"""
    q_prompt = question['prompt']
    return f"""【题目】
{q_prompt}

【该题的真实答案/参考真值 (仅供你生成教学示例时使用, 不要暴露给学生)】
{json.dumps(answer, ensure_ascii=False, indent=2)}

请按要求生成一段思维链, 使学生模型能从中学到正确的推理方式与最终答案。
"""


# ============================================================
# 示例选择: 分层抽样
# ============================================================
def select_examples(train_questions: List[Dict],
                     train_answers_map: Dict,
                     module: str,
                     k: int = 3,
                     diversity_keys: Optional[List[str]] = None) -> List[Dict]:
    """
    从训练题目中分层抽 k 个示例, 优先选择多样性高的 (不同 vin/不同时段/不同道路)
    """
    pool = [q for q in train_questions if q.get('module', '').startswith(
        module.replace('S3_', 'S3_').replace('T', 'T'))]
    if not pool:
        # 模块名兼容
        pool = train_questions

    if len(pool) <= k:
        return pool

    # 多样性聚类
    if diversity_keys is None:
        diversity_keys = ['vin']
    seen_keys = set()
    selected = []
    random.shuffle(pool)
    for q in pool:
        key = tuple(q.get(dk, '') for dk in diversity_keys)
        if key not in seen_keys:
            seen_keys.add(key)
            selected.append(q)
        if len(selected) >= k:
            break
    # 不够再随机补
    if len(selected) < k:
        for q in pool:
            if q not in selected:
                selected.append(q)
            if len(selected) >= k:
                break
    return selected[:k]


# ============================================================
# 生成 CoT 示例
# ============================================================
def generate_cot_for_example(teacher_client: LLMClient,
                              question: Dict, answer: Dict,
                              module: str) -> str:
    """让教师模型为一个示例生成 CoT 推理链"""
    info = MODULE_INFO.get(module, {})
    is_vision = info.get('needs_vision', False)
    sys_prompt = TEACHER_COT_SYSTEM["vision" if is_vision else "text"]

    user_prompt = build_teacher_prompt(question, answer, module)

    # 视觉模块: 教师必须看真图才能生成 image-to-text 描述
    image_paths = question.get('image_paths', []) if is_vision else None
    if image_paths and not all(os.path.exists(p) for p in image_paths):
        # 部分图缺失则降级为纯文本 CoT
        image_paths = None

    cot = teacher_client.call(
        prompt=user_prompt,
        image_paths=image_paths,
        system_prompt=sys_prompt,
        temperature=0.2,
        max_tokens=1024,
    )
    return cot


# ============================================================
# 拼接 few-shot prompt
# ============================================================
def build_fewshot_prompt(target_q: Dict,
                          examples: List[Dict],
                          module: str) -> str:
    """
    将 K 个 (输入 + CoT + 答案) 示例拼到目标题前。
    视觉模块的示例图像信息已通过教师文本化进 CoT, 因此只把 CoT 拼进 prompt;
    目标题如果是视觉模块, 仍由 runner 加载真图。
    """
    info = MODULE_INFO.get(module, {})
    header = "以下是同类题目的范例, 每个范例包含完整的解题思维链:\n\n"
    examples_text = []
    for i, ex in enumerate(examples):
        ex_block = f"""===== 范例 {i+1} =====
{ex['prompt']}

【参考解答】
{ex['cot_text']}

==============="""
        examples_text.append(ex_block)

    target_block = f"""\n现在请用同样的方式解答下面这道题。如果有附图, 请像范例那样先观察再推理:

{target_q['prompt']}"""

    return header + "\n\n".join(examples_text) + target_block


# ============================================================
# 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--module', required=True,
                        help='模块名: G1a/G1b/G1c/G2a/.../S1/S1b/S2/S3_T0..T5')
    parser.add_argument('--train_questions', required=True,
                        help='训练池题目 JSON (从 70% 段生成)')
    parser.add_argument('--train_answers', required=True)
    parser.add_argument('--eval_questions', required=True,
                        help='评估集题目 JSON (从 30% 段生成)')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--teacher_model', default='gpt-4o',
                        help='教师 VLM 用于生成 CoT')
    parser.add_argument('--k', type=int, default=3)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.train_questions, encoding='utf-8') as f:
        train_q = json.load(f)
    with open(args.train_answers, encoding='utf-8') as f:
        train_a = json.load(f)
    train_a_map = {a['question_id']: a for a in train_a}

    with open(args.eval_questions, encoding='utf-8') as f:
        eval_q = json.load(f)

    # === Step 1: 选 k 个示例 ===
    print(f"[选示例] 模块={args.module}, k={args.k}")
    examples = select_examples(train_q, train_a_map, args.module,
                                k=args.k,
                                diversity_keys=['vin', 'trip_id'])
    print(f"  选出 {len(examples)} 个示例")

    # === Step 2: 调用教师 VLM 生成 CoT ===
    teacher = LLMClient(args.teacher_model)
    enriched_examples = []
    for i, ex in enumerate(examples):
        ex_ans = train_a_map.get(ex['question_id'], {})
        print(f"  [生成 CoT {i+1}/{len(examples)}] {ex['question_id']}")
        cot_text = generate_cot_for_example(teacher, ex, ex_ans, args.module)
        enriched = dict(ex)
        enriched['cot_text'] = cot_text
        enriched['answer'] = ex_ans
        enriched_examples.append(enriched)
        # 保存中间结果以备复用
    
    out_examples = os.path.join(args.output_dir,
                                 f'{args.module}_fewshot_examples.json')
    with open(out_examples, 'w', encoding='utf-8') as f:
        json.dump(enriched_examples, f, ensure_ascii=False, indent=2)
    print(f"[✓] 示例保存至 {out_examples}")

    # === Step 3: 构造 few-shot prompt 版本的评估题 ===
    fs_eval = []
    for q in eval_q:
        new_q = dict(q)
        new_q['prompt'] = build_fewshot_prompt(q, enriched_examples,
                                                 args.module)
        new_q['fewshot_examples_used'] = [
            ex['question_id'] for ex in enriched_examples]
        fs_eval.append(new_q)

    out_q = os.path.join(args.output_dir,
                          f'{args.module}_questions_fewshot.json')
    with open(out_q, 'w', encoding='utf-8') as f:
        json.dump(fs_eval, f, ensure_ascii=False, indent=2)
    print(f"[✓] Few-shot 评估题保存至 {out_q}")


if __name__ == '__main__':
    main()
