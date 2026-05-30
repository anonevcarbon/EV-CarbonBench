"""
G1a/G1b/G1c 切分适配器
============================================
原项目的 g1a_chart_questions.py / g1b_geo_questions.py / g1c_cross_modal.py
会渲染大量图表 PNG, 重写代价高。本脚本接受原项目的输出, 按 trip_id
切分成 train_questions/ 和 eval_questions/ 两份。

切分键:
  - G1a: 题目 segment_info.trip_ids 中任一 trip 落在 train 池 → train
  - G1b: 题目 trip_id 落在 train 池 → train
  - G1c: 同 G1b

注意: 由于 G1a 的"运营片段"可能横跨多个 trip, 边界情况以多数表决.

输入:
  --questions     原项目输出的 *_questions.json
  --answers       原项目输出的 *_answers.json
  --train_trip_ids  train_trip_ids.json (data_split 输出)
  --eval_trip_ids   eval_trip_ids.json
  --module        G1a / G1b / G1c
  --output_train_dir  训练池题目输出目录
  --output_eval_dir   评估题目输出目录
"""
import os, json, argparse
from collections import Counter
from typing import Dict, List


def get_trip_ids_from_question(q: Dict, module: str) -> List[str]:
    """从一道题里抽取关联的 trip_id 列表"""
    if module == 'G1a':
        return q.get('segment_info', {}).get('trip_ids', [])
    elif module in ('G1b', 'G1c'):
        # G1b: 直接 q['trip_id'], 或藏在 image_path 文件名里
        if 'trip_id' in q:
            return [q['trip_id']]
        # 从 image_path 提取
        for k in ('image_path', 'geo_image_path'):
            v = q.get(k)
            if v:
                fn = os.path.basename(v)
                # 形如 LZY..._trip_<tid>.png
                if '_trip_' in fn:
                    tid = fn.split('_trip_')[-1].rsplit('.', 1)[0]
                    # 反推完整 trip_id
                    vin = fn.split('_trip_')[0]
                    return [f'{vin}_trip_{tid}']
        return []
    return []


def majority_vote(trip_ids: List[str], train_set: set) -> str:
    """跨多 trip 的题目按多数投票决定切分归属"""
    if not trip_ids:
        return 'unknown'
    in_train = sum(1 for t in trip_ids if t in train_set)
    return 'train' if in_train > len(trip_ids) / 2 else 'eval'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--questions', required=True)
    parser.add_argument('--answers', required=True)
    parser.add_argument('--train_trip_ids', required=True)
    parser.add_argument('--eval_trip_ids', required=True)
    parser.add_argument('--module', required=True,
                        choices=['G1a', 'G1b', 'G1c'])
    parser.add_argument('--output_train_dir', required=True)
    parser.add_argument('--output_eval_dir', required=True)
    args = parser.parse_args()

    os.makedirs(args.output_train_dir, exist_ok=True)
    os.makedirs(args.output_eval_dir, exist_ok=True)

    with open(args.questions, encoding='utf-8') as f:
        questions = json.load(f)
    with open(args.answers, encoding='utf-8') as f:
        answers = json.load(f)
    with open(args.train_trip_ids, encoding='utf-8') as f:
        train_set = set(json.load(f))
    with open(args.eval_trip_ids, encoding='utf-8') as f:
        eval_set = set(json.load(f))

    a_map = {a['question_id']: a for a in answers}

    train_q, eval_q, unk = [], [], []
    train_a, eval_a = [], []
    for q in questions:
        tids = get_trip_ids_from_question(q, args.module)
        bucket = majority_vote(tids, train_set)
        ans = a_map.get(q['question_id'])
        if bucket == 'train':
            train_q.append(q)
            if ans: train_a.append(ans)
        elif bucket == 'eval':
            eval_q.append(q)
            if ans: eval_a.append(ans)
        else:
            unk.append(q)

    # 保存
    name = args.module.lower()
    with open(os.path.join(args.output_train_dir,
                            f'{name}_questions.json'),
              'w', encoding='utf-8') as f:
        json.dump(train_q, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_train_dir, f'{name}_answers.json'),
              'w', encoding='utf-8') as f:
        json.dump(train_a, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_eval_dir, f'{name}_questions.json'),
              'w', encoding='utf-8') as f:
        json.dump(eval_q, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_eval_dir, f'{name}_answers.json'),
              'w', encoding='utf-8') as f:
        json.dump(eval_a, f, ensure_ascii=False, indent=2)

    print(f"\n[{args.module}] 切分完成:")
    print(f"  train: {len(train_q)} 题")
    print(f"  eval:  {len(eval_q)} 题")
    print(f"  归属不明: {len(unk)} 题 (未输出)")

    # 警告: 如果原输出题量太少, 切分后某一边可能为空
    if len(eval_q) == 0 or len(train_q) == 0:
        print(f"\n  [警告] 原项目 {args.module} 总题量={len(questions)},"
              f" 切分后某侧为空. 建议直接调用原 {args.module} 生成器,"
              f" 用全量数据生成评估题; 训练池用 q_gen_text_modules.py 单独构造.")


if __name__ == '__main__':
    main()
