"""
Stage 2 全模块的 70/30 数据切分
============================================
原则:
  - 以 segment_id 为最小单元
  - 按 (vin, time_period, dominant_road_type) 分层抽样
  - 70% → 微调池 + few-shot 示例池
  - 30% → 评估集（所有模块共享同一份评估段）
  - 同一 trip 的不同段不允许跨集（避免数据泄漏）

输出:
  data_split/train_segment_ids.json      # 70% 段 ID
  data_split/eval_segment_ids.json       # 30% 段 ID
  data_split/split_summary.json
"""
import os, json, random, argparse
from collections import defaultdict
from typing import List, Dict

RANDOM_SEED = 42


def split_by_trip(all_segments: List[Dict], train_ratio: float = 0.70):
    """
    按 trip 分组分层抽样: 同一 trip 的所有段必须在同一集
    分层键: (vin, time_period, dominant_road_type)
    """
    random.seed(RANDOM_SEED)

    # 1) 按 trip_id 聚合段
    trip_to_segs = defaultdict(list)
    for seg in all_segments:
        trip_to_segs[seg['trip_id']].append(seg)

    # 2) 每个 trip 的代表性分层键 = 该 trip 第一段的键
    trip_strata = {}
    for tid, segs in trip_to_segs.items():
        s0 = segs[0]
        key = (s0.get('vin'), s0.get('time_period'), s0.get('dominant_road_type'))
        trip_strata[tid] = key

    # 3) 按分层键分组 trip
    strata_groups = defaultdict(list)
    for tid, key in trip_strata.items():
        strata_groups[key].append(tid)

    train_trip_ids, eval_trip_ids = set(), set()
    for key, trips in strata_groups.items():
        random.shuffle(trips)
        n_train = max(1, int(len(trips) * train_ratio))
        if len(trips) == 1:
            train_trip_ids.add(trips[0])
        else:
            for t in trips[:n_train]:
                train_trip_ids.add(t)
            for t in trips[n_train:]:
                eval_trip_ids.add(t)

    # 4) 展开成 segment_id
    train_seg_ids = [s['segment_id'] for s in all_segments
                     if s['trip_id'] in train_trip_ids]
    eval_seg_ids = [s['segment_id'] for s in all_segments
                    if s['trip_id'] in eval_trip_ids]

    return train_seg_ids, eval_seg_ids, train_trip_ids, eval_trip_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--meta_path', required=True,
                        help='s1_segments_all_meta.json 路径')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--train_ratio', type=float, default=0.70)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.meta_path, 'r', encoding='utf-8') as f:
        all_segments = json.load(f)
    print(f"加载 {len(all_segments)} 段")

    train_segs, eval_segs, train_trips, eval_trips = split_by_trip(
        all_segments, args.train_ratio)

    # 保存
    with open(os.path.join(args.output_dir, 'train_segment_ids.json'),
              'w', encoding='utf-8') as f:
        json.dump(sorted(train_segs), f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, 'eval_segment_ids.json'),
              'w', encoding='utf-8') as f:
        json.dump(sorted(eval_segs), f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, 'train_trip_ids.json'),
              'w', encoding='utf-8') as f:
        json.dump(sorted(train_trips), f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, 'eval_trip_ids.json'),
              'w', encoding='utf-8') as f:
        json.dump(sorted(eval_trips), f, ensure_ascii=False, indent=2)

    summary = {
        'random_seed': RANDOM_SEED,
        'train_ratio': args.train_ratio,
        'total_segments': len(all_segments),
        'train_segments': len(train_segs),
        'eval_segments': len(eval_segs),
        'train_trips': len(train_trips),
        'eval_trips': len(eval_trips),
        'split_strategy': 'trip-level stratified by (vin, time_period, dominant_road_type)',
    }
    with open(os.path.join(args.output_dir, 'split_summary.json'),
              'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"切分完成")
    print(f"  训练池: {len(train_segs)} 段 ({len(train_trips)} 趟)")
    print(f"  评估集: {len(eval_segs)} 段 ({len(eval_trips)} 趟)")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
