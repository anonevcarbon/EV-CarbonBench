"""
Stage 2 模块路由表
============================================
为每个模块声明:
  - 需要的图像类型 (None / chart / geo / chart+geo / multi-modal-real)
  - 模型必须支持的能力 (text / vision)
  - prompt 来源
"""

# 与论文 §4.3 的 7 模块对应 (代码用 G1/G2/G3/S1/S1b/S2/S3 命名)
MODULE_INFO = {
    # ========== General Tier ==========
    "G1a": {
        "name": "时序图表数据读取",
        "paper_module": "G1 (Visual recognition - chart reading)",
        "n_questions": 20,
        "needs_vision": True,
        "image_sources": ["chart_image"],          # 来自 g1a_questions.json
        "image_dir_key": "G1A_CHART_DIR",
        "scoring": "auto_match",
    },
    "G1b": {
        "name": "地理影像语义",
        "paper_module": "G1 (Visual recognition - geo-image)",
        "n_questions": 20,
        "needs_vision": True,
        "image_sources": ["image_path"],
        "image_dir_key": "ABS_PATH",
        "scoring": "auto_match",
    },
    "G1c": {
        "name": "跨模态推理",
        "paper_module": "G1 (Visual recognition - cross-modal)",
        "n_questions": 20,
        "needs_vision": True,
        "image_sources": ["chart_image", "geo_image_path"],
        "image_dir_key": "G1C_CHART_DIR",
        "scoring": "llm_judge",
    },
    "G3a": {
        "name": "JSON 结构化输出",
        "paper_module": "G2 (Instruction following - JSON)",
        "n_questions": 20,
        "needs_vision": False,
        "image_sources": [],
        "scoring": "auto_rule",
    },
    "G3b": {
        "name": "Markdown 表格生成",
        "paper_module": "G2 (Instruction following - table)",
        "n_questions": 20,
        "needs_vision": False,
        "image_sources": [],
        "scoring": "auto_rule",
    },
    # ========== Domain Tier ==========
    "G2a": {
        "name": "能耗归因 CoT",
        "paper_module": "S1-a (Domain CoT - energy attribution)",
        "n_questions": 20,
        "needs_vision": False,
        "image_sources": [],
        "scoring": "llm_judge",
    },
    "G2b": {
        "name": "异常诊断 CoT",
        "paper_module": "S1-b (Domain CoT - anomaly diagnosis)",
        "n_questions": 15,
        "needs_vision": False,
        "image_sources": [],
        "scoring": "llm_judge",
    },
    "G2c": {
        "name": "减排策略 CoT",
        "paper_module": "S1-c (Domain CoT - mitigation strategy)",
        "n_questions": 15,
        "needs_vision": False,
        "image_sources": [],
        "scoring": "llm_judge",
    },
    "G2d": {
        "name": "物理比较 CoT",
        "paper_module": "S1-d (Domain CoT - qualitative comparison)",
        "n_questions": 10,
        "needs_vision": False,
        "image_sources": [],
        "scoring": "llm_judge",
    },
    "S1": {
        "name": "数值能耗估算",
        "paper_module": "S2-a (Numerical energy estimation)",
        "n_questions": 150,
        "needs_vision": False,
        "image_sources": [],
        "scoring": "tiered_mape",
    },
    "S1b": {
        "name": "物理一致性判断",
        "paper_module": "S2-b (Physical consistency judgment)",
        "n_questions": 35,
        "needs_vision": False,
        "image_sources": [],
        "scoring": "binary_acc",
    },
    "S2": {
        "name": "碳核算报告生成",
        "paper_module": "S3 (Report generation)",
        "n_questions": 10,
        "needs_vision": False,
        "image_sources": [],
        "scoring": "llm_judge",
    },
    # ========== S3 多模态融合 (T0..T5) — T2~T5 真图 ==========
    "S3_T0": {
        "name": "S3-T0 数值基线",
        "paper_module": "S4-T0",
        "n_questions": 150,
        "needs_vision": False,
        "image_sources": [],
        "scoring": "tiered_mape",
    },
    "S3_T1": {
        "name": "S3-T1 +文本描述",
        "paper_module": "S4-T1",
        "n_questions": 150,
        "needs_vision": False,
        "image_sources": [],
        "scoring": "tiered_mape",
    },
    "S3_T2": {
        "name": "S3-T2 +真实卫星图",
        "paper_module": "S4-T2 (true satellite image)",
        "n_questions": 150,
        "needs_vision": True,           # 修正: 论文设计是真图
        "image_sources": ["satellite"],
        "scoring": "tiered_mape",
    },
    "S3_T3": {
        "name": "S3-T3 +真实用地图",
        "paper_module": "S4-T3 (true land-use image)",
        "n_questions": 150,
        "needs_vision": True,
        "image_sources": ["satellite", "landuse"],
        "scoring": "tiered_mape",
    },
    "S3_T4": {
        "name": "S3-T4 +真实路网图",
        "paper_module": "S4-T4 (true road-network image)",
        "n_questions": 150,
        "needs_vision": True,
        "image_sources": ["satellite", "landuse", "roadnet"],
        "scoring": "tiered_mape",
    },
    "S3_T5": {
        "name": "S3-T5 全模态(真图)",
        "paper_module": "S4-T5 (full multimodal)",
        "n_questions": 150,
        "needs_vision": True,
        "image_sources": ["satellite", "landuse", "roadnet", "terrain"],
        "scoring": "tiered_mape",
    },
    # ========== S3-conflict 多模态冲突探针 (论文 S4-conflict) ==========
    "S3_conflict": {
        "name": "S3-conflict 多模态冲突探针",
        "paper_module": "S4-conflict",
        "n_questions": 30,
        "needs_vision": True,
        "image_sources": ["satellite", "landuse", "roadnet", "terrain"],
        "scoring": "conflict_detection",  # detect_acc + attribution_acc
    },
}


def list_text_modules():
    return [m for m, info in MODULE_INFO.items() if not info["needs_vision"]]


def list_vision_modules():
    return [m for m, info in MODULE_INFO.items() if info["needs_vision"]]


def list_all_modules():
    return list(MODULE_INFO.keys())
