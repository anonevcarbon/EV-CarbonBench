"""
S3 多模态融合题目生成 (修正版 v2)
============================================
关键修正:
  - T2/T3/T4/T5 使用真实地理图像 (PNG via base64)，不再用文字模拟
  - 题目 JSON 中记录每张图的绝对路径, runner 加载真图喂给 VLM
  - prompt 不再插入伪视觉描述，只标注 "[请参考附图: xxx]"

产物:
  s3_t0_questions.json     # 纯数值, 无图
  s3_t1_questions.json     # 数值+自然语言文本描述, 无图
  s3_t2_questions.json     # 数值+文本+【真卫星图】
  s3_t3_questions.json     # 数值+文本+【真卫星+用地图】
  s3_t4_questions.json     # 数值+文本+【真卫星+用地+路网图】
  s3_t5_questions.json     # 数值+文本+【真四类图全量】
  s3_answers.json          # 共享 ground truth
"""
import os, json, random, argparse
from typing import List, Dict

random.seed(42)

STYLE_MAP = {'aggressive': '激进', 'moderate': '适中',
             'gentle': '温和', 'unknown': '未知'}
PERIOD_MAP = {'morning_peak': '早高峰', 'evening_peak': '晚高峰',
              'off_peak': '平峰', 'night': '夜间', 'unknown': '未知'}


def numerical_block(seg: Dict) -> str:
    return f"""【数值数据】
车型: BYD E6 | 距离: {seg['distance_km']*1000:.0f}m | 时长: {seg['duration_s']}s
均速: {seg['avg_speed']:.1f}km/h | 最高车速: {seg['max_speed']:.1f}km/h
正加速度均值: {seg['pos_acc_mean']:.3f}m/s² | 怠速比例: {seg['idle_ratio']*100:.1f}%
起始SOC: {seg['soc_start']:.1f}% | 温度: {seg['temperature_c']:.1f}°C
时段: {PERIOD_MAP.get(seg['time_period'], '')}"""


def text_description_block(seg: Dict) -> str:
    """T1 文本描述 - 不假装是视觉信息"""
    speed_desc = '畅通' if seg['avg_speed'] > 30 else (
        '缓行' if seg['avg_speed'] > 15 else '拥堵')
    style_desc = STYLE_MAP.get(seg['driving_style'], '未知')
    return f"""【路线与工况描述】
该路段位于{seg.get('district', '深圳市')}, 沿{seg.get('dominant_road_type', '城市道路')}行驶,
交通状况{speed_desc}, 驾驶风格{style_desc}, 怠速比例{seg['idle_ratio']*100:.1f}%,
正加速度均值{seg['pos_acc_mean']:.3f}m/s²。
天气{seg.get('weather_desc', '')}, 温度{seg['temperature_c']:.1f}°C。"""


def get_image_path(image_root: str, vin: str, trip_id: str, img_type: str) -> str:
    """与原项目 config.get_image_path 等价"""
    short_tid = trip_id.replace(f"{vin}_", "").replace("trip_", "")
    return os.path.join(image_root, img_type, vin,
                        f"{vin}_trip_{short_tid}.png")


# ============================================================
# 6 档 prompt 生成
# ============================================================

def prompt_t0(seg: Dict) -> Dict:
    p = f"""请估算该路段的能耗。

距离: {seg['distance_km']*1000:.0f}m | 时长: {seg['duration_s']}s
均速: {seg['avg_speed']:.1f}km/h | 起始SOC: {seg['soc_start']:.1f}%
温度: {seg['temperature_c']:.1f}°C | 时段: {PERIOD_MAP.get(seg['time_period'], '')}

输出: E_seg(kWh)= EC_rate(kWh/km)= CO2(kg)="""
    return {"prompt": p, "image_paths": []}


def prompt_t1(seg: Dict) -> Dict:
    p = f"""你是电动公交能耗评估专家。请根据以下数据估算该路段的能耗。

{numerical_block(seg)}

{text_description_block(seg)}

输出: E_seg(kWh)= EC_rate(kWh/km)= CO2(kg)="""
    return {"prompt": p, "image_paths": []}


def prompt_t2(seg: Dict, image_root: str) -> Dict:
    """T2: T1 + 真实卫星图"""
    sat = get_image_path(image_root, seg['vin'], seg['trip_id'], 'satellite')
    p = f"""你是电动公交能耗评估专家。请综合数值数据、文本描述和【附图: 卫星遥感图像】估算该路段的能耗。
卫星图反映了该路段周边的城市形态、建筑密度和绿化覆盖, 这些信息可帮助你判断交通模式与能耗水平。

{numerical_block(seg)}

{text_description_block(seg)}

【附图说明】
图1: 该路段的卫星遥感图。请观察建筑密度、道路宽度、地物类型, 推断交通模式。

输出: E_seg(kWh)= EC_rate(kWh/km)= CO2(kg)="""
    return {"prompt": p, "image_paths": [sat]}


def prompt_t3(seg: Dict, image_root: str) -> Dict:
    """T3: T1 + 卫星 + 用地图"""
    sat = get_image_path(image_root, seg['vin'], seg['trip_id'], 'satellite')
    landuse = get_image_path(image_root, seg['vin'], seg['trip_id'], 'landuse')
    p = f"""你是电动公交能耗评估专家。请综合数值数据、文本描述和【附图: 卫星图+用地类型图】估算该路段的能耗。
用地类型图显示沿途的功能分区(居住、商业、工业、绿地), 用地组成直接影响行驶模式与停站频率。

{numerical_block(seg)}

{text_description_block(seg)}

【附图说明】
图1: 卫星遥感图。
图2: 用地类型分类图(色块表示不同功能区)。

输出: E_seg(kWh)= EC_rate(kWh/km)= CO2(kg)="""
    return {"prompt": p, "image_paths": [sat, landuse]}


def prompt_t4(seg: Dict, image_root: str) -> Dict:
    """T4: T1 + 卫星 + 用地 + 路网"""
    sat = get_image_path(image_root, seg['vin'], seg['trip_id'], 'satellite')
    landuse = get_image_path(image_root, seg['vin'], seg['trip_id'], 'landuse')
    roadnet = get_image_path(image_root, seg['vin'], seg['trip_id'], 'roadnet')
    p = f"""你是电动公交能耗评估专家。请综合数值数据、文本描述和【附图: 卫星图+用地图+路网图】估算该路段的能耗。
路网图显示道路层级、交叉口密度和拓扑结构, 决定速度剖面与再生制动机会。

{numerical_block(seg)}

{text_description_block(seg)}

【附图说明】
图1: 卫星遥感图。 图2: 用地类型图。 图3: 路网拓扑图(线条表示道路骨架)。

输出: E_seg(kWh)= EC_rate(kWh/km)= CO2(kg)="""
    return {"prompt": p, "image_paths": [sat, landuse, roadnet]}


def prompt_t5(seg: Dict, image_root: str) -> Dict:
    """T5: 全模态 - 4 类真图 + 完整文本"""
    sat = get_image_path(image_root, seg['vin'], seg['trip_id'], 'satellite')
    landuse = get_image_path(image_root, seg['vin'], seg['trip_id'], 'landuse')
    roadnet = get_image_path(image_root, seg['vin'], seg['trip_id'], 'roadnet')
    terrain = get_image_path(image_root, seg['vin'], seg['trip_id'], 'terrain')
    p = f"""你是电动公交能耗评估专家。请综合所有数据(数值、文本描述、4类附图)估算该路段的能耗。
你需要做的: (1) 从数值数据读取关键工况; (2) 从文本理解上下文;
(3) 从卫星图判断城市形态; (4) 从用地图判断功能分区; (5) 从路网图判断交通拓扑;
(6) 从地形图判断起伏; (7) 综合得出能耗估算。

{numerical_block(seg)}

{text_description_block(seg)}

【附图说明】
图1: 卫星遥感图。 图2: 用地类型图。 图3: 路网拓扑图。 图4: 地形高程图。

输出: E_seg(kWh)= EC_rate(kWh/km)= CO2(kg)="""
    return {"prompt": p, "image_paths": [sat, landuse, roadnet, terrain]}


# ============================================================
# S3-conflict 题目生成 (论文 S4-conflict)
# ============================================================

def generate_conflict_questions(segments: List[Dict], image_root: str,
                                  n: int = 30) -> List[Dict]:
    """
    多模态冲突探针:
      在 4 张真图基础上, 选 1 张图替换为另一辆车/另一段的图(语义级扰动),
      让模型 (i) 判断有无冲突, (ii) 找出最不可信模态。

    实现策略:
      - 一半题目无冲突 (label='no_conflict')
      - 一半题目有冲突, 在 satellite/landuse/roadnet/terrain 中替换 1 张
    """
    random.shuffle(segments)
    items = []

    n_no_conflict = n // 2
    n_with_conflict = n - n_no_conflict

    # 1) 无冲突: 4 张真图都对应同一段
    for seg in segments[:n_no_conflict]:
        imgs = {
            t: get_image_path(image_root, seg['vin'], seg['trip_id'], t)
            for t in ['satellite', 'landuse', 'roadnet', 'terrain']
        }
        items.append({
            'seg': seg,
            'images': imgs,
            'image_paths_ordered': [imgs['satellite'], imgs['landuse'],
                                     imgs['roadnet'], imgs['terrain']],
            'has_conflict': False,
            'replaced_modality': None,
            'image_labels': ['satellite', 'landuse', 'roadnet', 'terrain'],
        })

    # 2) 有冲突: 替换 1 张图
    seg_pool = segments[n_no_conflict:n_no_conflict + n_with_conflict]
    other_pool = segments[n_no_conflict + n_with_conflict:n_no_conflict +
                          n_with_conflict * 3]

    modalities = ['satellite', 'landuse', 'roadnet', 'terrain']
    for i, seg in enumerate(seg_pool):
        if i >= len(other_pool):
            break
        # 找一段尽量"语义不同"的段作为干扰源 (不同行政区或不同路型)
        donor = None
        for cand in other_pool[i:]:
            if (cand.get('district') != seg.get('district') or
                    cand.get('dominant_road_type') !=
                    seg.get('dominant_road_type')):
                donor = cand
                break
        if donor is None:
            donor = other_pool[i]

        replaced = random.choice(modalities)
        imgs = {
            t: get_image_path(image_root, seg['vin'], seg['trip_id'], t)
            for t in modalities
        }
        # 替换
        imgs[replaced] = get_image_path(
            image_root, donor['vin'], donor['trip_id'], replaced)

        items.append({
            'seg': seg,
            'donor_seg': donor,
            'images': imgs,
            'image_paths_ordered': [imgs['satellite'], imgs['landuse'],
                                     imgs['roadnet'], imgs['terrain']],
            'has_conflict': True,
            'replaced_modality': replaced,
            'image_labels': ['satellite', 'landuse', 'roadnet', 'terrain'],
        })

    random.shuffle(items)
    return items


def generate_conflict_prompt(item: Dict) -> str:
    seg = item['seg']
    p = f"""你是电动公交能耗分析专家。下面给出一个路段的工况摘要和【4张配套地理图】(顺序: 卫星图、用地图、路网图、地形图)。
请仔细比对所有信息源, 判断这4张图是否互相一致, 是否与工况描述吻合。

{numerical_block(seg)}

{text_description_block(seg)}

【4张附图】
图1(卫星图)、 图2(用地图)、 图3(路网图)、 图4(地形图)

请回答以下两个问题:
1. 上述模态信息是否存在冲突? (回答: 一致 / 冲突)
2. 如果存在冲突, 哪一张图最不可信? (回答: 卫星图 / 用地图 / 路网图 / 地形图 / 无)

请严格按以下格式输出:
冲突判断: <一致|冲突>
最不可信模态: <卫星图|用地图|路网图|地形图|无>"""
    return p


# ============================================================
# 主流程
# ============================================================
PROMPT_GEN = {
    'T0': lambda seg, root: prompt_t0(seg),
    'T1': lambda seg, root: prompt_t1(seg),
    'T2': lambda seg, root: prompt_t2(seg, root),
    'T3': lambda seg, root: prompt_t3(seg, root),
    'T4': lambda seg, root: prompt_t4(seg, root),
    'T5': lambda seg, root: prompt_t5(seg, root),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--meta_path', required=True,
                        help='s1_segments_all_meta.json')
    parser.add_argument('--eval_seg_ids', required=True,
                        help='eval_segment_ids.json (30%评估集)')
    parser.add_argument('--image_root', required=True,
                        help='4 类地理图根目录')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--n_segments', type=int, default=150)
    parser.add_argument('--include_conflict', action='store_true', default=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.meta_path, 'r', encoding='utf-8') as f:
        all_segments = json.load(f)
    with open(args.eval_seg_ids, 'r', encoding='utf-8') as f:
        eval_ids = set(json.load(f))

    eval_segs = [s for s in all_segments if s['segment_id'] in eval_ids]
    print(f"评估集共 {len(eval_segs)} 段")

    if len(eval_segs) > args.n_segments:
        random.seed(42)
        eval_segs = random.sample(eval_segs, args.n_segments)
    print(f"S3 主任务采样 {len(eval_segs)} 段")

    # === T0..T5 ===
    for cfg, gen in PROMPT_GEN.items():
        questions = []
        for i, seg in enumerate(eval_segs):
            qid = f"S3_{cfg}_{i+1:04d}"
            r = gen(seg, args.image_root)
            questions.append({
                'question_id': qid,
                'module': f'S3_{cfg}',
                'config': cfg,
                'segment_id': seg['segment_id'],
                'trip_id': seg['trip_id'],
                'vin': seg['vin'],
                'prompt': r['prompt'],
                'image_paths': r['image_paths'],   # 真实图像绝对路径
                'answer_type': 'numerical_tolerance',
            })
        out = os.path.join(args.output_dir, f's3_{cfg.lower()}_questions.json')
        with open(out, 'w', encoding='utf-8') as f:
            json.dump(questions, f, ensure_ascii=False, indent=2)
        print(f"[✓] {cfg}: {len(questions)} 题 → {out}")

    # === 共享答案 ===
    answers = []
    for seg in eval_segs:
        answers.append({
            'segment_id': seg['segment_id'],
            'gt_e_seg_kwh': seg['gt_e_seg_kwh'],
            'gt_ec_rate': seg['gt_ec_rate'],
            'gt_co2_kg': seg['gt_co2_kg'],
            'gt_soc_delta': seg.get('soc_start', 0) - seg.get('soc_end', 0),
        })
    with open(os.path.join(args.output_dir, 's3_answers.json'),
              'w', encoding='utf-8') as f:
        json.dump(answers, f, ensure_ascii=False, indent=2)

    # === S3-conflict ===
    if args.include_conflict:
        # 用未被采样到的 eval 段做 conflict 探针 (避免和 T0..T5 重复)
        unused = [s for s in all_segments
                  if s['segment_id'] in eval_ids and s not in eval_segs]
        if len(unused) < 60:
            unused = [s for s in all_segments if s['segment_id'] in eval_ids]
        conflict_items = generate_conflict_questions(
            unused, args.image_root, n=30)

        conflict_q, conflict_a = [], []
        for i, item in enumerate(conflict_items):
            qid = f"S3_conflict_{i+1:04d}"
            conflict_q.append({
                'question_id': qid,
                'module': 'S3_conflict',
                'segment_id': item['seg']['segment_id'],
                'vin': item['seg']['vin'],
                'prompt': generate_conflict_prompt(item),
                'image_paths': item['image_paths_ordered'],
                'image_labels': item['image_labels'],
                'answer_type': 'conflict_detection',
            })
            conflict_a.append({
                'question_id': qid,
                'has_conflict': item['has_conflict'],
                'gt_label': '冲突' if item['has_conflict'] else '一致',
                'replaced_modality': item['replaced_modality'],
                'gt_attribution': {
                    'satellite': '卫星图', 'landuse': '用地图',
                    'roadnet': '路网图', 'terrain': '地形图',
                    None: '无'
                }[item['replaced_modality']],
            })
        with open(os.path.join(args.output_dir,
                                's3_conflict_questions.json'),
                  'w', encoding='utf-8') as f:
            json.dump(conflict_q, f, ensure_ascii=False, indent=2)
        with open(os.path.join(args.output_dir,
                                's3_conflict_answers.json'),
                  'w', encoding='utf-8') as f:
            json.dump(conflict_a, f, ensure_ascii=False, indent=2)
        print(f"[✓] S3-conflict: {len(conflict_q)} 题")


if __name__ == '__main__':
    main()
