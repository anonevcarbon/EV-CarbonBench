"""
Stage 2 统一推理 runner
============================================
覆盖维度:
  - 模型: 任意 model_id (来自 MODEL_REGISTRY)
  - 模式: zeroshot / finetuned / fewshot
  - 模块: 所有 G1/G2/G3/S1/S1b/S2/S3_T0..T5/S3_conflict

关键设计:
  - 自动根据 module 决定是否传图 (MODULE_INFO[m].needs_vision)
  - 视觉模块如果模型不支持 vision → 抛错并跳过
  - 题目 JSON 中已包含 image_paths (绝对路径), runner 加载真图
  - LoRA 模式: 通过 LLMClient(lora_adapter_path=...) 调用 vLLM 加载的适配器

输出:
  predictions/{model_id}/{mode}/{module}_predictions.json
"""
import os, json, argparse, time, sys
from typing import List, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.model_registry import LLMClient
from configs.module_routing import MODULE_INFO


def load_questions(path: str) -> List[Dict]:
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def get_question_path(module: str, mode: str,
                       questions_root: str, fewshot_dir: Optional[str]
                       ) -> str:
    """根据模式选择题目文件"""
    if mode == 'fewshot' and fewshot_dir:
        # few-shot 题目已 prepend 示例
        p = os.path.join(fewshot_dir, f'{module}_questions_fewshot.json')
        if os.path.exists(p):
            return p
    # zero-shot / finetuned 都用原题目
    return os.path.join(questions_root, f'{module.lower()}_questions.json')


def call_with_module(client: LLMClient, q: Dict, module: str,
                      max_tokens: int = 2048) -> str:
    """
    根据模块类型决定是否传图。
    视觉模块: 题目 JSON 中的 image_paths 必须存在且模型支持 vision。
    """
    info = MODULE_INFO[module]
    needs_vision = info['needs_vision']

    image_paths = None
    if needs_vision:
        image_paths = q.get('image_paths', [])
        # 兼容旧格式 G1a/G1b
        if not image_paths:
            if 'chart_image' in q and q['chart_image']:
                image_paths = [q['chart_image']]
            if 'image_path' in q and q['image_path']:
                image_paths = [q['image_path']]
            if 'geo_image_path' in q and q['geo_image_path']:
                image_paths = (image_paths or []) + [q['geo_image_path']]
        # 过滤不存在的
        image_paths = [p for p in image_paths if p and os.path.exists(p)]
        if not image_paths and needs_vision:
            return "[ERROR] image_paths missing or not found"

    # 系统提示
    if module.startswith('S1') and module != 'S1b':
        sys_p = "你是电动公交能耗评估专家。请基于工况数据严格按要求格式输出数值。"
    elif module == 'S1b':
        sys_p = "你是电动公交能耗分析专家。请根据物理知识判断声称能耗是否合理。"
    elif module.startswith('G1'):
        sys_p = "你是电动公交能耗与碳核算分析专家, 请根据图表/影像作答。"
    elif module.startswith('G2'):
        sys_p = "你是电动公交能耗分析专家, 请进行多步推理。"
    elif module.startswith('G3'):
        sys_p = "你是电动公交评估系统, 请严格按格式输出。"
    elif module == 'S2':
        sys_p = "你是电动公交碳核算报告撰写专家。"
    elif module.startswith('S3'):
        sys_p = "你是电动公交能耗评估专家。请综合所有可用模态信息估算路段能耗。"
    else:
        sys_p = ""

    # 不同模块需要的 token 数
    if module == 'S2':
        max_t = 4096
    elif module.startswith('G2'):
        max_t = 2048
    elif module == 'S3_conflict':
        max_t = 256
    else:
        max_t = max_tokens

    return client.call(prompt=q['prompt'],
                        image_paths=image_paths,
                        system_prompt=sys_p,
                        temperature=0.0,
                        max_tokens=max_t)


def run_module(client: LLMClient, module: str, q_path: str,
                pred_path: str, delay: float = 0.5):
    """跑一个模块, 支持断点续跑"""
    questions = load_questions(q_path)

    # 视觉模块预检
    info = MODULE_INFO[module]
    if info['needs_vision'] and not client.supports_vision():
        print(f"[跳过] {module} 需要视觉, 但 {client.model_id} 不支持")
        return

    # 续跑
    predictions = []
    done = set()
    if os.path.exists(pred_path):
        with open(pred_path, encoding='utf-8') as f:
            predictions = json.load(f)
        done = {p['question_id'] for p in predictions}
        print(f"  [续跑] 已完成 {len(done)}/{len(questions)}")

    for i, q in enumerate(questions):
        qid = q['question_id']
        if qid in done:
            continue
        print(f"  [{i+1}/{len(questions)}] {qid}", end=' ', flush=True)
        out = call_with_module(client, q, module)
        predictions.append({'question_id': qid, 'model_output': out})
        print(f"OK ({len(out)}字符)")

        # 每 5 题保存一次
        if len(predictions) % 5 == 0:
            with open(pred_path, 'w', encoding='utf-8') as f:
                json.dump(predictions, f, ensure_ascii=False, indent=2)
        time.sleep(delay)

    with open(pred_path, 'w', encoding='utf-8') as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
    print(f"[✓] {module} → {pred_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_id', required=True,
                        help='MODEL_REGISTRY 中的 key')
    parser.add_argument('--mode', required=True,
                        choices=['zeroshot', 'finetuned', 'fewshot'])
    parser.add_argument('--modules', nargs='+', required=True,
                        help='要跑的模块列表, 或 "all"')
    parser.add_argument('--questions_root', required=True,
                        help='评估题目目录 (含各模块 *_questions.json)')
    parser.add_argument('--fewshot_dir', default=None,
                        help='few-shot 题目目录 (含 *_questions_fewshot.json)')
    parser.add_argument('--lora_adapter', default=None,
                        help='finetuned 模式下指向 adapter 路径')
    parser.add_argument('--predictions_root', required=True)
    parser.add_argument('--delay', type=float, default=0.5)
    args = parser.parse_args()

    # 模式校验
    if args.mode == 'finetuned' and not args.lora_adapter:
        raise ValueError("finetuned 模式必须指定 --lora_adapter")
    if args.mode == 'fewshot' and not args.fewshot_dir:
        raise ValueError("fewshot 模式必须指定 --fewshot_dir")

    # 模块展开
    if 'all' in args.modules:
        modules = list(MODULE_INFO.keys())
    else:
        modules = args.modules

    # 初始化 LLM client
    client = LLMClient(model_id=args.model_id,
                        lora_adapter_path=args.lora_adapter
                        if args.mode == 'finetuned' else None)

    # 输出目录
    out_dir = os.path.join(args.predictions_root,
                            args.model_id, args.mode)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"模型: {args.model_id} | 模式: {args.mode}")
    print(f"模块: {modules}")
    print(f"输出: {out_dir}")
    if args.lora_adapter:
        print(f"LoRA: {args.lora_adapter}")
    print(f"{'='*70}\n")

    for m in modules:
        if m not in MODULE_INFO:
            print(f"[跳过] 未知模块: {m}")
            continue
        q_path = get_question_path(m, args.mode,
                                     args.questions_root, args.fewshot_dir)
        if not os.path.exists(q_path):
            print(f"[跳过] {m}: 题目文件不存在 {q_path}")
            continue

        pred_path = os.path.join(out_dir, f'{m}_predictions.json')
        print(f"\n=== [{m}] {MODULE_INFO[m]['name']} ===")
        run_module(client, m, q_path, pred_path, delay=args.delay)


if __name__ == '__main__':
    main()
