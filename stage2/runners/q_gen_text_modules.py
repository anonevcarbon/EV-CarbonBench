"""
Split-Aware 文本模块题目生成器
============================================
覆盖论文中所有非视觉模块: S1, S1b, S2, G2a, G2b, G2c, G2d, G3a, G3b
  - 接受 --segment_ids 或 --trip_ids 过滤, 严格遵守 70/30 切分
  - --mode train: 输出训练池题目, 数量较大 (用于微调和 few-shot 抽样)
  - --mode eval:  输出评估集题目, 严格按论文规定数量

输入:
  --meta_path     s1_segments_all_meta.json   (从原始项目 S1 生成器获得)
  --segment_ids   train/eval segment ID 列表 (data_split/ 输出)
  --output_dir    输出目录
  --mode          train | eval
  --module        要生成的模块 (S1/S1b/S2/G2a/G2b/G2c/G2d/G3a/G3b/all)

输出: {output_dir}/{module_lower}_questions.json + {module_lower}_answers.json
"""
import os, json, random, argparse
from collections import defaultdict
from typing import List, Dict, Optional, Tuple

# 论文规定的 eval 集数量
EVAL_SIZES = {
    'S1':  150,
    'S1b':  35,
    'S2':   10,
    'G2a':  20,
    'G2b':  15,
    'G2c':  15,
    'G2d':  10,
    'G3a':  20,
    'G3b':  20,
}

# 训练池每模块上限 (避免某模块过大)
TRAIN_SIZES = {
    'S1':  2000,
    'S1b':  500,
    'S2':   100,
    'G2a':  200,
    'G2b':  150,
    'G2c':  150,
    'G2d':  100,
    'G3a':  200,
    'G3b':  200,
}

EC_RATE_MIN = 0.05
EC_RATE_MAX = 0.50
CARBON_FACTOR = 0.4268

STYLE_MAP = {'aggressive': '激进', 'moderate': '适中',
              'gentle': '温和', 'unknown': '未知'}
PERIOD_MAP = {'morning_peak': '早高峰(7:00-9:00)',
               'evening_peak': '晚高峰(17:00-19:00)',
               'off_peak': '平峰', 'night': '夜间', 'unknown': '未知'}
ROAD_MAP = {'highway': '高速', 'arterial': '主干道',
             'secondary': '次干道', 'residential': '居住区道路',
             'unknown': '城市道路'}


# ============================================================
# 数据分层抽样 (在已过滤的池内做 stratified sampling)
# ============================================================
def stratified_sample(segments: List[Dict], n: int,
                       strata_keys: Tuple = ('vin', 'time_period',
                                              'dominant_road_type'),
                       seed: int = 42) -> List[Dict]:
    if len(segments) <= n:
        return segments
    random.seed(seed)
    strata = defaultdict(list)
    for s in segments:
        key = tuple(s.get(k, 'unknown') for k in strata_keys)
        strata[key].append(s)
    sampled = []
    for key, segs in strata.items():
        k = max(1, round(len(segs) / len(segments) * n))
        k = min(k, len(segs))
        sampled.extend(random.sample(segs, k))
    if len(sampled) < n:
        remaining = [s for s in segments
                      if s['segment_id'] not in {x['segment_id'] for x in sampled}]
        sampled.extend(random.sample(remaining,
                                       min(n - len(sampled), len(remaining))))
    if len(sampled) > n:
        sampled = random.sample(sampled, n)
    return sampled


# ============================================================
# S1 数值能耗估算
# ============================================================
def gen_s1_prompt(seg: Dict) -> str:
    return f"""你是电动公交能耗评估专家。请基于工况数据估算该路段的能耗。

【车辆与路段】
车型: BYD E6 (额定容量60kWh) | 路段ID: {seg['segment_id']}
距离: {seg['distance_km']*1000:.0f}m | 时长: {seg['duration_s']}s

【运动学】
平均车速: {seg['avg_speed']:.2f}km/h | 最高车速: {seg['max_speed']:.2f}km/h
正加速度均值: {seg['pos_acc_mean']:.4f}m/s² | 怠速比例: {seg['idle_ratio']*100:.2f}%

【电气】
起始SOC: {seg['soc_start']:.2f}% | 驾驶风格: {STYLE_MAP.get(seg['driving_style'], '未知')}

【道路】
主导道路类型: {ROAD_MAP.get(seg['dominant_road_type'], '城市道路')}
高程变化: {seg.get('elevation_diff', 0):+.1f}m

【环境】
时段: {PERIOD_MAP.get(seg['time_period'], '未知')}
温度: {seg['temperature_c']:.1f}°C | 天气: {seg.get('weather_desc', '晴')}

请直接输出 (无需推导过程):
E_seg(kWh)=
EC_rate(kWh/km)=
CO2(kg)="""


def gen_s1(segments: List[Dict], n: int) -> Tuple[List, List]:
    sampled = stratified_sample(segments, n)
    questions, answers = [], []
    for i, seg in enumerate(sampled):
        qid = f"S1_{i+1:04d}"
        questions.append({
            'question_id': qid, 'module': 'S1',
            'segment_id': seg['segment_id'], 'trip_id': seg['trip_id'],
            'vin': seg['vin'],
            'prompt': gen_s1_prompt(seg),
            'image_paths': [],
        })
        answers.append({
            'question_id': qid, 'segment_id': seg['segment_id'],
            'gt_e_seg_kwh': seg['gt_e_seg_kwh'],
            'gt_ec_rate': seg['gt_ec_rate'],
            'gt_co2_kg': seg['gt_co2_kg'],
            'gt_soc_delta': seg.get('soc_start', 0) - seg.get('soc_end', 0),
            'pc_positive': seg['gt_e_seg_kwh'] > 0,
            'pc_rate_in_range': EC_RATE_MIN <= seg['gt_ec_rate'] <= EC_RATE_MAX,
        })
    return questions, answers


# ============================================================
# S1b 物理一致性判断
# ============================================================
def gen_s1b_prompt(seg: Dict, claimed_e: float) -> str:
    """给出工况 + 一个声称值, 让模型判断是否物理合理"""
    return f"""你是电动公交能耗分析专家。请判断给定声称值在物理上是否合理。

【路段工况】
距离: {seg['distance_km']*1000:.0f}m | 时长: {seg['duration_s']}s
平均车速: {seg['avg_speed']:.2f}km/h | 最高车速: {seg['max_speed']:.2f}km/h
正加速度均值: {seg['pos_acc_mean']:.4f}m/s² | 怠速比例: {seg['idle_ratio']*100:.2f}%
驾驶风格: {STYLE_MAP.get(seg['driving_style'], '未知')}
时段: {PERIOD_MAP.get(seg['time_period'], '未知')}
温度: {seg['temperature_c']:.1f}°C
道路类型: {ROAD_MAP.get(seg['dominant_road_type'], '城市道路')}
高程变化: {seg.get('elevation_diff', 0):+.1f}m

【声称值】
该路段的能耗 E_seg = {claimed_e:.4f} kWh
对应能耗率 EC_rate = {claimed_e / seg['distance_km']:.4f} kWh/km

参考: 城市电动公交合理 EC_rate 区间约为 {EC_RATE_MIN}-{EC_RATE_MAX} kWh/km
(夏季高温/冬季严寒/严重拥堵可上限突破至 0.7 kWh/km)

请回答: 上述声称值在物理上是否合理?
- 严格按以下格式输出 (一行):
判断: <合理|不合理>
依据: <一句话理由>"""


def gen_s1b(segments: List[Dict], n: int) -> Tuple[List, List]:
    """一半真值, 一半扰动"""
    sampled = stratified_sample(segments, n)
    questions, answers = [], []
    rng = random.Random(43)
    for i, seg in enumerate(sampled):
        qid = f"S1b_{i+1:04d}"
        is_real = (i % 2 == 0)
        if is_real:
            claimed = seg['gt_e_seg_kwh']
            label = '合理'
            v_type = 'real'
            reasoning = f"声称能耗率 {claimed/seg['distance_km']:.3f} kWh/km 落在合理区间"
        else:
            # 选择一种违反类型
            v_type = rng.choice(['too_high_5x', 'too_high_50x',
                                  'negative', 'wrong_unit'])
            if v_type == 'too_high_5x':
                claimed = seg['gt_e_seg_kwh'] * 5.0
                reasoning = "声称值是真值的 5 倍, 远超合理上限"
            elif v_type == 'too_high_50x':
                claimed = seg['gt_e_seg_kwh'] * 50.0
                reasoning = "声称值是真值的 50 倍, 量级错误"
            elif v_type == 'negative':
                claimed = -abs(seg['gt_e_seg_kwh'])
                reasoning = "能耗为负数 (除非纯下坡再生制动占主导, 此处不满足条件)"
            else:  # wrong_unit
                claimed = seg['gt_e_seg_kwh'] * 1000  # 错把 kWh 当 Wh 表示
                reasoning = "声称值疑似单位错误 (kWh vs Wh 混淆)"
            label = '不合理'

        questions.append({
            'question_id': qid, 'module': 'S1b',
            'segment_id': seg['segment_id'], 'trip_id': seg['trip_id'],
            'vin': seg['vin'],
            'prompt': gen_s1b_prompt(seg, claimed),
            'image_paths': [],
            'claimed_value': claimed,
        })
        answers.append({
            'question_id': qid, 'segment_id': seg['segment_id'],
            'label': label,
            'violation_type': v_type,
            'gt_e_seg_kwh': seg['gt_e_seg_kwh'],
            'claimed_value': claimed,
            'reasoning': reasoning,
        })
    return questions, answers


# ============================================================
# S2 碳核算报告生成 (按 vin × date 聚合)
# ============================================================
def aggregate_daily(segments: List[Dict]) -> List[Dict]:
    """把段聚合成 (vin, date) 级日运营摘要"""
    by_day = defaultdict(list)
    for s in segments:
        # date 从 trip_id 中推断, 形如 LZY..._trip_20231012_001
        tid = s.get('trip_id', '')
        date_part = ''
        for tok in tid.split('_'):
            if len(tok) == 8 and tok.isdigit():
                date_part = tok; break
        key = (s['vin'], date_part or 'unknown')
        by_day[key].append(s)

    daily = []
    for (vin, date), segs in by_day.items():
        if len(segs) < 5: continue
        total_e = sum(s['gt_e_seg_kwh'] for s in segs)
        total_d = sum(s['distance_km'] for s in segs)
        total_co2 = sum(s['gt_co2_kg'] for s in segs)
        total_dur = sum(s['duration_s'] for s in segs)
        avg_speed = total_d / (total_dur / 3600) if total_dur else 0
        ec_rate = total_e / total_d if total_d else 0
        ec_rates = [s['gt_ec_rate'] for s in segs]
        mean = sum(ec_rates) / len(ec_rates)
        sd = (sum((r - mean)**2 for r in ec_rates) / len(ec_rates))**0.5
        anomalies = sum(1 for r in ec_rates if abs(r - mean) > 2*sd)
        trip_ids = list({s['trip_id'] for s in segs})
        daily.append({
            'vin': vin, 'date': date, 'n_segments': len(segs),
            'n_trips': len(trip_ids), 'trip_ids': trip_ids,
            'total_distance_km': round(total_d, 3),
            'total_duration_s': total_dur,
            'avg_speed_kmh': round(avg_speed, 2),
            'total_energy_kwh': round(total_e, 4),
            'avg_ec_rate': round(ec_rate, 4),
            'total_co2_kg': round(total_co2, 4),
            'n_anomaly_segments': anomalies,
        })
    return daily


def gen_s2_prompt(d: Dict) -> str:
    return f"""你是电动公交碳核算报告撰写专家。请基于以下日运营数据为车辆 {d['vin']}
撰写 {d['date']} 的碳核算分析报告。报告必须严格包含以下 6 个章节:

【日运营数据】
车辆: {d['vin']} | 日期: {d['date']}
出车次数: {d['n_trips']} 趟 | 路段数: {d['n_segments']} 段
总里程: {d['total_distance_km']:.2f} km | 总时长: {d['total_duration_s']/3600:.2f} h
平均车速: {d['avg_speed_kmh']:.2f} km/h
日总能耗: {d['total_energy_kwh']:.2f} kWh
日均能耗率: {d['avg_ec_rate']:.4f} kWh/km
日总碳排: {d['total_co2_kg']:.2f} kg
异常段数 (|z|>2): {d['n_anomaly_segments']} 段

请输出格式:
# 1. 运行总结
[2-3 段, 概述当日运行情况]

# 2. 能耗分析
[能耗水平评估、异常段分析]

# 3. 碳排放核算
[基于 {CARBON_FACTOR} kgCO2/kWh 的电网排放因子计算]

# 4. 异常识别
[列出主要异常并给出可能原因]

# 5. 车队基线对比
[与典型城市电动公交基线 0.20 kWh/km 对比]

# 6. 减排建议
[3-5 条可执行建议]

输出长度: 800-1500 token。"""


def gen_s2(segments: List[Dict], n: int) -> Tuple[List, List]:
    daily = aggregate_daily(segments)
    if len(daily) > n:
        random.seed(42)
        daily = random.sample(daily, n)
    questions, answers = [], []
    for i, d in enumerate(daily):
        qid = f"S2_{i+1:04d}"
        questions.append({
            'question_id': qid, 'module': 'S2', 'vin': d['vin'],
            'date': d['date'],
            'prompt': gen_s2_prompt(d),
            'image_paths': [],
            'daily_aggregate': d,
        })
        answers.append({
            'question_id': qid, 'vin': d['vin'], 'date': d['date'],
            'gt_aggregates': d,
            'required_sections': ['运行总结', '能耗分析', '碳排放核算',
                                    '异常识别', '车队基线对比', '减排建议'],
        })
    return questions, answers


# ============================================================
# G2a 能耗归因 CoT
# ============================================================
def gen_g2a_prompt(seg_a: Dict, seg_b: Dict) -> str:
    return f"""你是电动公交能耗分析专家。下面给出同一辆车 {seg_a['vin']} 的两段相邻行程,
请分析它们能耗差异的来源, 并定量分解贡献因子。

【行程 A】
路段ID: {seg_a['segment_id']} | 距离: {seg_a['distance_km']*1000:.0f}m
平均车速: {seg_a['avg_speed']:.2f}km/h | 怠速比例: {seg_a['idle_ratio']*100:.2f}%
正加速度均值: {seg_a['pos_acc_mean']:.4f}m/s² | 风格: {STYLE_MAP.get(seg_a['driving_style'], '未知')}
温度: {seg_a['temperature_c']:.1f}°C | 道路: {ROAD_MAP.get(seg_a['dominant_road_type'], '')}
能耗率: {seg_a['gt_ec_rate']:.4f} kWh/km

【行程 B】
路段ID: {seg_b['segment_id']} | 距离: {seg_b['distance_km']*1000:.0f}m
平均车速: {seg_b['avg_speed']:.2f}km/h | 怠速比例: {seg_b['idle_ratio']*100:.2f}%
正加速度均值: {seg_b['pos_acc_mean']:.4f}m/s² | 风格: {STYLE_MAP.get(seg_b['driving_style'], '未知')}
温度: {seg_b['temperature_c']:.1f}°C | 道路: {ROAD_MAP.get(seg_b['dominant_road_type'], '')}
能耗率: {seg_b['gt_ec_rate']:.4f} kWh/km

请按 4 步推理:
(1) 哪段能耗率更高, 高多少 (绝对值 + 相对百分比)?
(2) 列出 3-5 个可能贡献差异的工程因子并按重要性排序;
(3) 对每个因子估算贡献占比 (总和 = 100%);
(4) 给出主要结论 (一句话)。"""


def gen_g2a(segments: List[Dict], n: int) -> Tuple[List, List]:
    """配对同一辆车 EC_rate 差异较大的两段"""
    by_vin = defaultdict(list)
    for s in segments:
        by_vin[s['vin']].append(s)

    pairs = []
    rng = random.Random(44)
    for vin, segs in by_vin.items():
        if len(segs) < 4: continue
        segs_sorted = sorted(segs, key=lambda x: x['gt_ec_rate'])
        # 取低 25% 和高 25% 配对
        q = max(1, len(segs_sorted) // 4)
        low = segs_sorted[:q]; high = segs_sorted[-q:]
        for _ in range(min(20, len(low), len(high))):
            pairs.append((rng.choice(low), rng.choice(high)))
    if len(pairs) > n:
        pairs = pairs[:n]

    questions, answers = [], []
    for i, (a, b) in enumerate(pairs):
        qid = f"G2a_{i+1:04d}"
        diff = b['gt_ec_rate'] - a['gt_ec_rate']
        rel = diff / a['gt_ec_rate'] if a['gt_ec_rate'] > 0 else 0
        questions.append({
            'question_id': qid, 'module': 'G2a',
            'segment_id': b['segment_id'],   # 用高能耗段作为主键
            'paired_segment_id': a['segment_id'],
            'trip_id': b['trip_id'], 'vin': b['vin'],
            'prompt': gen_g2a_prompt(a, b),
            'image_paths': [],
        })
        answers.append({
            'question_id': qid,
            'segment_id': b['segment_id'],
            'higher': 'B', 'absolute_diff_kwh_per_km': round(diff, 4),
            'relative_diff_pct': round(rel * 100, 2),
            'expected_factors': self_explain_factors(a, b),
        })
    return questions, answers


def self_explain_factors(a: Dict, b: Dict) -> Dict:
    """构造参考因子分解 (作为 LLM-as-Judge 的对照)"""
    factors = {}
    if abs(a['avg_speed'] - b['avg_speed']) > 5:
        factors['avg_speed'] = 'high' if b['avg_speed'] > a['avg_speed'] else 'low'
    if abs(a['idle_ratio'] - b['idle_ratio']) > 0.1:
        factors['idle_ratio'] = 'higher in B' if b['idle_ratio'] > a['idle_ratio'] else 'lower'
    if abs(a['pos_acc_mean'] - b['pos_acc_mean']) > 0.1:
        factors['pos_acc'] = 'higher in B' if b['pos_acc_mean'] > a['pos_acc_mean'] else 'lower'
    if abs(a['temperature_c'] - b['temperature_c']) > 5:
        factors['temperature'] = f"diff={b['temperature_c']-a['temperature_c']:+.1f}C"
    if a['dominant_road_type'] != b['dominant_road_type']:
        factors['road_type'] = f"{a['dominant_road_type']} vs {b['dominant_road_type']}"
    return factors


# ============================================================
# G2b 异常诊断 CoT
# ============================================================
def gen_g2b(segments: List[Dict], n: int) -> Tuple[List, List]:
    """选择 |z|>2 的 EC_rate 异常段"""
    by_vin = defaultdict(list)
    for s in segments:
        by_vin[s['vin']].append(s)
    anomalies = []
    for vin, segs in by_vin.items():
        if len(segs) < 10: continue
        rates = [s['gt_ec_rate'] for s in segs]
        mean = sum(rates) / len(rates)
        sd = (sum((r-mean)**2 for r in rates) / len(rates))**0.5
        if sd < 1e-6: continue
        for s in segs:
            z = (s['gt_ec_rate'] - mean) / sd
            if abs(z) > 2:
                anomalies.append((s, z, mean, sd))

    random.seed(45); random.shuffle(anomalies)
    anomalies = anomalies[:n]

    questions, answers = [], []
    for i, (seg, z, mean, sd) in enumerate(anomalies):
        qid = f"G2b_{i+1:04d}"
        prompt = f"""你是电动公交异常诊断专家。下面这一路段的能耗率显著偏离同车均值,
请进行因果分析。

【该段工况】
路段ID: {seg['segment_id']} | 距离: {seg['distance_km']*1000:.0f}m
平均车速: {seg['avg_speed']:.2f}km/h | 怠速比例: {seg['idle_ratio']*100:.2f}%
正加速度均值: {seg['pos_acc_mean']:.4f}m/s² | 风格: {STYLE_MAP.get(seg['driving_style'], '未知')}
温度: {seg['temperature_c']:.1f}°C | 道路: {ROAD_MAP.get(seg['dominant_road_type'], '')}
能耗率: {seg['gt_ec_rate']:.4f} kWh/km

【同车基线】
均值 = {mean:.4f} kWh/km | 标准差 = {sd:.4f} | z 分数 = {z:+.2f}

请按 4 步推理:
(1) 异常方向 (高于/低于均值, 多少 σ)?
(2) 列出 3 个最可能的物理/工况原因, 按概率排序;
(3) 给出对每个原因的"反事实证伪": 如果该假设为真, 还应观察到什么数据特征?
(4) 给出诊断结论。"""
        questions.append({
            'question_id': qid, 'module': 'G2b',
            'segment_id': seg['segment_id'], 'trip_id': seg['trip_id'],
            'vin': seg['vin'], 'prompt': prompt, 'image_paths': [],
            'z_score': round(z, 2),
        })
        answers.append({
            'question_id': qid, 'segment_id': seg['segment_id'],
            'direction': 'high' if z > 0 else 'low', 'z_score': round(z, 2),
            'baseline_mean': round(mean, 4), 'baseline_sd': round(sd, 4),
        })
    return questions, answers


# ============================================================
# G2c 减排建议 CoT
# ============================================================
def gen_g2c(segments: List[Dict], n: int) -> Tuple[List, List]:
    sampled = stratified_sample(segments, n)
    questions, answers = [], []
    for i, seg in enumerate(sampled):
        qid = f"G2c_{i+1:04d}"
        prompt = f"""你是电动公交减排策略顾问。基于以下路段数据, 提出可量化的减排建议。

【路段工况】
路段ID: {seg['segment_id']} | 距离: {seg['distance_km']*1000:.0f}m
平均车速: {seg['avg_speed']:.2f}km/h | 怠速比例: {seg['idle_ratio']*100:.2f}%
正加速度均值: {seg['pos_acc_mean']:.4f}m/s² | 风格: {STYLE_MAP.get(seg['driving_style'], '未知')}
温度: {seg['temperature_c']:.1f}°C | 道路: {ROAD_MAP.get(seg['dominant_road_type'], '')}
当前能耗率: {seg['gt_ec_rate']:.4f} kWh/km
对应碳排: {seg['gt_co2_kg']:.4f} kg

请按以下格式输出:
(1) 主要可优化点 (列出 3 项, 按潜力排序);
(2) 对每项给出: [建议措施] [预期能耗下降 %] [可行性评估] [实施成本];
(3) 综合预期: 该段能耗率可降至多少 kWh/km;
(4) 减排量估算: 实施全部建议后年减排 (假设此段每日运行 30 次, 年运行 300 天)。"""
        questions.append({
            'question_id': qid, 'module': 'G2c',
            'segment_id': seg['segment_id'], 'trip_id': seg['trip_id'],
            'vin': seg['vin'], 'prompt': prompt, 'image_paths': [],
        })
        answers.append({
            'question_id': qid, 'segment_id': seg['segment_id'],
            'gt_ec_rate': seg['gt_ec_rate'],
            'gt_co2_kg': seg['gt_co2_kg'],
            'realistic_floor_ec_rate': max(EC_RATE_MIN,
                                              seg['gt_ec_rate'] * 0.7),
        })
    return questions, answers


# ============================================================
# G2d 物理比较 CoT (定性, 不给真值)
# ============================================================
def gen_g2d(segments: List[Dict], n: int) -> Tuple[List, List]:
    """三段比较, 让模型按物理直觉排序 (不给 EC_rate)"""
    rng = random.Random(46)
    by_vin = defaultdict(list)
    for s in segments:
        by_vin[s['vin']].append(s)
    triples = []
    for vin, segs in by_vin.items():
        if len(segs) < 6: continue
        for _ in range(20):
            triples.append(rng.sample(segs, 3))
    rng.shuffle(triples)
    triples = triples[:n]

    questions, answers = [], []
    for i, (a, b, c) in enumerate(triples):
        qid = f"G2d_{i+1:04d}"
        prompt = f"""你是电动公交能耗分析专家。给出 3 个路段的工况摘要 (不给真实能耗),
请基于物理直觉 + 工程经验对其能耗率排序。

A: 车速{a['avg_speed']:.1f}km/h, 怠速{a['idle_ratio']*100:.1f}%, 加速{a['pos_acc_mean']:.3f}m/s², 温度{a['temperature_c']:.1f}°C, 道路{ROAD_MAP.get(a['dominant_road_type'], '')}
B: 车速{b['avg_speed']:.1f}km/h, 怠速{b['idle_ratio']*100:.1f}%, 加速{b['pos_acc_mean']:.3f}m/s², 温度{b['temperature_c']:.1f}°C, 道路{ROAD_MAP.get(b['dominant_road_type'], '')}
C: 车速{c['avg_speed']:.1f}km/h, 怠速{c['idle_ratio']*100:.1f}%, 加速{c['pos_acc_mean']:.3f}m/s², 温度{c['temperature_c']:.1f}°C, 道路{ROAD_MAP.get(c['dominant_road_type'], '')}

请输出:
(1) 能耗率从低到高排序 (例如 B<A<C);
(2) 关键判据 (3-5 句, 解释为何这样排);
(3) 排序的不确定性来源 (哪些因素可能逆转排序)。"""
        # 真实排序
        order = sorted([(a, 'A'), (b, 'B'), (c, 'C')],
                        key=lambda x: x[0]['gt_ec_rate'])
        gt_order = '<'.join(o[1] for o in order)
        questions.append({
            'question_id': qid, 'module': 'G2d',
            'segment_id': a['segment_id'], 'trip_id': a['trip_id'],
            'vin': a['vin'], 'prompt': prompt, 'image_paths': [],
            'segments': [a['segment_id'], b['segment_id'], c['segment_id']],
        })
        answers.append({
            'question_id': qid,
            'gt_order': gt_order,
            'ec_rates': {'A': a['gt_ec_rate'], 'B': b['gt_ec_rate'],
                          'C': c['gt_ec_rate']},
        })
    return questions, answers


# ============================================================
# G3a JSON 结构化输出
# ============================================================
def gen_g3a(segments: List[Dict], n: int) -> Tuple[List, List]:
    sampled = stratified_sample(segments, n)
    questions, answers = [], []
    for i, seg in enumerate(sampled):
        qid = f"G3a_{i+1:04d}"
        prompt = f"""你是电动公交评估系统。请严格按以下 JSON 模板输出, 字段名/单位/类型必须完全一致。

【输入】
trip_id: {seg['trip_id']}
distance_km: {seg['distance_km']:.4f}
avg_speed_kmh: {seg['avg_speed']:.2f}
gt_ec_rate: {seg['gt_ec_rate']:.4f}
gt_co2_kg: {seg['gt_co2_kg']:.4f}
driving_style: {seg['driving_style']}

【输出 JSON 模板】
{{
  "trip_id": <字符串>,
  "E_seg_kwh": <数值, 4 位小数>,
  "EC_rate_kwh_per_km": <数值, 4 位小数>,
  "CO2_kg": <数值, 4 位小数>,
  "driving_style": <"aggressive"|"moderate"|"gentle">,
  "risk_level": <"low"|"medium"|"high">,
  "confidence": <数值, 范围 [0,1]>
}}
仅输出 JSON, 不要其他文字。"""
        questions.append({
            'question_id': qid, 'module': 'G3a',
            'segment_id': seg['segment_id'], 'trip_id': seg['trip_id'],
            'vin': seg['vin'], 'prompt': prompt, 'image_paths': [],
        })
        risk = ('high' if seg['gt_ec_rate'] > 0.40
                 else ('medium' if seg['gt_ec_rate'] > 0.25 else 'low'))
        answers.append({
            'question_id': qid, 'segment_id': seg['segment_id'],
            'expected_json': {
                'trip_id': seg['trip_id'],
                'E_seg_kwh': round(seg['gt_e_seg_kwh'], 4),
                'EC_rate_kwh_per_km': round(seg['gt_ec_rate'], 4),
                'CO2_kg': round(seg['gt_co2_kg'], 4),
                'driving_style': seg['driving_style'],
                'risk_level': risk, 'confidence': 0.85,
            }
        })
    return questions, answers


# ============================================================
# G3b Markdown 表格生成
# ============================================================
def gen_g3b(segments: List[Dict], n: int) -> Tuple[List, List]:
    """每题 3-5 个段, 让模型生成 Markdown 表格"""
    rng = random.Random(47)
    by_vin = defaultdict(list)
    for s in segments:
        by_vin[s['vin']].append(s)
    questions, answers = [], []
    qid_idx = 0
    for vin, segs in by_vin.items():
        if len(segs) < 5: continue
        for _ in range(min(3, len(segs) // 5)):
            qid_idx += 1
            if qid_idx > n: break
            rows = rng.sample(segs, min(5, len(segs)))
            qid = f"G3b_{qid_idx:04d}"
            inputs = "\n".join(
                f"段 {idx+1}: trip_id={s['trip_id']}, "
                f"distance_m={s['distance_km']*1000:.0f}, "
                f"duration_s={s['duration_s']}, "
                f"avg_speed_kmh={s['avg_speed']:.2f}, "
                f"ec_rate_kwh_per_km={s['gt_ec_rate']:.4f}, "
                f"co2_kg={s['gt_co2_kg']:.4f}, "
                f"road_type={s['dominant_road_type']}"
                for idx, s in enumerate(rows))
            prompt = f"""请将下面 {len(rows)} 个路段整理成 Markdown 表格, 格式如下:

| 行程ID | 距离(m) | 时长(s) | 均速(km/h) | 能耗率(kWh/km) | CO2(kg) | 道路类型 |
|---|---|---|---|---|---|---|
| ... | ... | ... | ... | ... | ... | ... |

末尾追加一行 "合计/平均" 汇总行。

【输入】
{inputs}

【输出】
仅输出 Markdown 表格, 不要前置说明。"""
            total_d = sum(s['distance_km']*1000 for s in rows)
            total_dur = sum(s['duration_s'] for s in rows)
            avg_v = total_d / 1000 / (total_dur / 3600) if total_dur else 0
            avg_ec = sum(s['gt_ec_rate'] for s in rows) / len(rows)
            total_co2 = sum(s['gt_co2_kg'] for s in rows)

            questions.append({
                'question_id': qid, 'module': 'G3b',
                'vin': vin, 'prompt': prompt, 'image_paths': [],
                'segments': [s['segment_id'] for s in rows],
            })
            answers.append({
                'question_id': qid,
                'expected_data': [
                    {'trip_id': s['trip_id'],
                     'distance_m': int(s['distance_km']*1000),
                     'duration_s': s['duration_s'],
                     'avg_speed': round(s['avg_speed'], 2),
                     'ec_rate': round(s['gt_ec_rate'], 4),
                     'co2_kg': round(s['gt_co2_kg'], 4),
                     'road_type': s['dominant_road_type']}
                    for s in rows
                ],
                'expected_summary': {
                    'total_distance_m': int(total_d),
                    'total_duration_s': total_dur,
                    'avg_speed': round(avg_v, 2),
                    'avg_ec_rate': round(avg_ec, 4),
                    'total_co2_kg': round(total_co2, 4),
                }
            })
        if qid_idx > n: break
    return questions, answers


# ============================================================
# 主入口
# ============================================================
GEN_FNS = {
    'S1':  gen_s1,
    'S1b': gen_s1b,
    'S2':  gen_s2,
    'G2a': gen_g2a,
    'G2b': gen_g2b,
    'G2c': gen_g2c,
    'G2d': gen_g2d,
    'G3a': gen_g3a,
    'G3b': gen_g3b,
}


def filter_by_segments(all_segs: List[Dict],
                        allowed_seg_ids: set) -> List[Dict]:
    return [s for s in all_segs if s['segment_id'] in allowed_seg_ids]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--meta_path', required=True,
                        help='s1_segments_all_meta.json')
    parser.add_argument('--segment_ids', required=True,
                        help='train/eval segment IDs JSON')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--mode', required=True,
                        choices=['train', 'eval'])
    parser.add_argument('--module', default='all',
                        help='S1/S1b/S2/G2a/.../G3b 或 all')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.meta_path, encoding='utf-8') as f:
        all_segs = json.load(f)
    with open(args.segment_ids, encoding='utf-8') as f:
        seg_ids = set(json.load(f))
    filtered = filter_by_segments(all_segs, seg_ids)
    print(f"[{args.mode}] 池: {len(filtered)} 段 (来自 {len(all_segs)} 全量)")

    sizes = TRAIN_SIZES if args.mode == 'train' else EVAL_SIZES

    modules = list(GEN_FNS.keys()) if args.module == 'all' else [args.module]
    for m in modules:
        if m not in GEN_FNS:
            print(f"[跳过] 未知模块 {m}"); continue
        n = sizes.get(m, 50)
        random.seed(42 + hash(m) % 1000)
        qs, ans = GEN_FNS[m](filtered, n)
        q_path = os.path.join(args.output_dir, f'{m.lower()}_questions.json')
        a_path = os.path.join(args.output_dir, f'{m.lower()}_answers.json')
        with open(q_path, 'w', encoding='utf-8') as f:
            json.dump(qs, f, ensure_ascii=False, indent=2)
        with open(a_path, 'w', encoding='utf-8') as f:
            json.dump(ans, f, ensure_ascii=False, indent=2)
        print(f"  [{m}] {len(qs)} 题 → {q_path}")


if __name__ == '__main__':
    main()
