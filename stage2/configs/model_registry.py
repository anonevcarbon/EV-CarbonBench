"""
多模态 LLM 调用统一接口
============================================
支持的模型类型:
  - 闭源 VLM via OpenAI 兼容 API: GPT-4o, Claude-3.5-Sonnet, Gemini, Qwen-VL-Max
  - 开源 VLM via 本地 vLLM/transformers: Qwen2.5-VL, LLaVA, InternVL, Gemma3
  - 开源纯文本 LLM: Qwen3, Llama-3 (用于 G2/S1/S2/G3 等不需要图像的模块)

每个 model_id 对应 MODEL_REGISTRY 里的一项配置, runner 根据 modality 决定:
  - 'vision' (G1-a/b/c, S3-T2~T5, S3-conflict): 必须用 VLM
  - 'text' (G2-a~d, G3-a/b, S1, S1-b, S2, S3-T0/T1): 文本 LLM 或 VLM 都行
"""
import os, base64, time
from typing import List, Dict, Optional, Any
from openai import OpenAI


# ============================================================
# 模型注册表
# ============================================================
MODEL_REGISTRY = {
    # --- 闭源 VLM ---
    "gpt-4o": {
        "type": "openai_compatible",
        "model_name": "gpt-4o-2024-08-06",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "supports_vision": True,
        "max_tokens": 2048,
    },
    "claude-3.5-sonnet": {
        "type": "anthropic_native",
        "model_name": "claude-3-5-sonnet-20241022",
        "api_key_env": "ANTHROPIC_API_KEY",
        "supports_vision": True,
        "max_tokens": 2048,
    },
    "gemini-1.5-pro": {
        "type": "openai_compatible",
        "model_name": "gemini-1.5-pro",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "api_key_env": "GEMINI_API_KEY",
        "supports_vision": True,
        "max_tokens": 2048,
    },
    "qwen-vl-max": {
        "type": "openai_compatible",
        "model_name": "qwen-vl-max",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "DASHSCOPE_API_KEY",
        "supports_vision": True,
        "max_tokens": 2048,
    },

    # --- 开源 VLM (本地 vLLM/local transformers) ---
    "qwen2.5-vl-7b": {
        "type": "openai_compatible",
        "model_name": "Qwen/Qwen2.5-VL-7B-Instruct",
        "base_url": "http://localhost:8001/v1",
        "api_key_env": None,
        "supports_vision": True,
        "max_tokens": 2048,
    },
    "qwen2.5-vl-32b": {
        "type": "openai_compatible",
        "model_name": "Qwen/Qwen2.5-VL-32B-Instruct",
        "base_url": "http://localhost:8002/v1",
        "api_key_env": None,
        "supports_vision": True,
        "max_tokens": 2048,
    },
    "internvl2.5-8b": {
        "type": "openai_compatible",
        "model_name": "OpenGVLab/InternVL2_5-8B",
        "base_url": "http://localhost:8003/v1",
        "api_key_env": None,
        "supports_vision": True,
        "max_tokens": 2048,
    },
    "llava-onevision-7b": {
        "type": "openai_compatible",
        "model_name": "lmms-lab/llava-onevision-qwen2-7b-ov",
        "base_url": "http://localhost:8004/v1",
        "api_key_env": None,
        "supports_vision": True,
        "max_tokens": 2048,
    },
    "gemma3-12b": {
        "type": "openai_compatible",
        "model_name": "google/gemma-3-12b-it",
        "base_url": "http://localhost:8005/v1",
        "api_key_env": None,
        "supports_vision": True,
        "max_tokens": 2048,
    },

    # --- 开源纯文本 (用于无图模块, 也用作 ablation baseline) ---
    "qwen3-8b": {
        "type": "openai_compatible",
        "model_name": "Qwen/Qwen3-8B",
        "base_url": "http://localhost:8010/v1",
        "api_key_env": None,
        "supports_vision": False,
        "max_tokens": 2048,
    },
    "llama3-8b": {
        "type": "openai_compatible",
        "model_name": "meta-llama/Meta-Llama-3-8B-Instruct",
        "base_url": "http://localhost:8011/v1",
        "api_key_env": None,
        "supports_vision": False,
        "max_tokens": 2048,
    },
}


# ============================================================
# 通用调用函数
# ============================================================
def encode_image_base64(image_path: str) -> tuple:
    """返回 (base64_str, mime_type)"""
    ext = os.path.splitext(image_path)[1].lower()
    mime = {".png": "image/png", ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg"}.get(ext, "image/png")
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8"), mime


def build_multimodal_content(prompt: str, image_paths: Optional[List[str]] = None,
                              api_format: str = "openai") -> Any:
    """
    构造多模态 message content
    api_format: 'openai' (OpenAI 兼容) 或 'anthropic' (Anthropic native)
    """
    if not image_paths:
        return prompt  # 纯文本

    if api_format == "openai":
        content = []
        for p in image_paths:
            if p and os.path.exists(p):
                b64, mime = encode_image_base64(p)
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"}
                })
        content.append({"type": "text", "text": prompt})
        return content

    elif api_format == "anthropic":
        content = []
        for p in image_paths:
            if p and os.path.exists(p):
                b64, mime = encode_image_base64(p)
                content.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": mime, "data": b64}
                })
        content.append({"type": "text", "text": prompt})
        return content


class LLMClient:
    """
    统一封装: 同时支持 OpenAI 兼容协议和 Anthropic native 协议
    """
    def __init__(self, model_id: str, lora_adapter_path: Optional[str] = None):
        if model_id not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model_id: {model_id}. "
                             f"Choose from {list(MODEL_REGISTRY.keys())}")
        self.cfg = MODEL_REGISTRY[model_id]
        self.model_id = model_id
        self.lora_adapter_path = lora_adapter_path

        api_key = (os.environ.get(self.cfg["api_key_env"], "EMPTY")
                   if self.cfg.get("api_key_env") else "EMPTY")

        if self.cfg["type"] == "openai_compatible":
            self.client = OpenAI(api_key=api_key,
                                 base_url=self.cfg["base_url"])
        elif self.cfg["type"] == "anthropic_native":
            import anthropic
            self.client = anthropic.Anthropic(api_key=api_key)

    def supports_vision(self) -> bool:
        return self.cfg.get("supports_vision", False)

    def call(self, prompt: str, image_paths: Optional[List[str]] = None,
             system_prompt: str = "", temperature: float = 0.0,
             max_tokens: Optional[int] = None,
             max_retries: int = 3) -> str:
        """
        统一调用接口
        - 如果 model 不支持 vision 但传了 image_paths, 抛错
        - LoRA 适配器通过 vLLM 的 model_name@adapter_name 语法加载
        """
        if image_paths and not self.supports_vision():
            raise ValueError(
                f"Model {self.model_id} does not support vision, "
                f"but {len(image_paths)} images were provided.")

        max_tokens = max_tokens or self.cfg.get("max_tokens", 2048)

        # vLLM LoRA 通过 model 参数指定 adapter (vllm serve --enable-lora)
        model_name = self.cfg["model_name"]
        if self.lora_adapter_path:
            adapter_id = os.path.basename(self.lora_adapter_path.rstrip('/'))
            model_name = adapter_id  # vLLM 加载 LoRA 后用 adapter 名字调用

        for attempt in range(max_retries):
            try:
                if self.cfg["type"] == "openai_compatible":
                    content = build_multimodal_content(
                        prompt, image_paths, api_format="openai")
                    messages = []
                    if system_prompt:
                        messages.append({"role": "system",
                                         "content": system_prompt})
                    messages.append({"role": "user", "content": content})

                    resp = self.client.chat.completions.create(
                        model=model_name,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    text = resp.choices[0].message.content or ""
                    # 处理 Qwen3 的 think 标签
                    if "</think>" in text:
                        text = text.split("</think>")[-1].strip()
                    return text

                elif self.cfg["type"] == "anthropic_native":
                    content = build_multimodal_content(
                        prompt, image_paths, api_format="anthropic")
                    if isinstance(content, str):
                        content = [{"type": "text", "text": content}]

                    kwargs = {
                        "model": model_name,
                        "messages": [{"role": "user", "content": content}],
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    if system_prompt:
                        kwargs["system"] = system_prompt
                    resp = self.client.messages.create(**kwargs)
                    return resp.content[0].text

            except Exception as e:
                print(f"  [API错误 attempt {attempt+1}/{max_retries}] {e}")
                if attempt < max_retries - 1:
                    time.sleep(3 * (attempt + 1))
                else:
                    return f"[API_ERROR] {e}"
        return "[API_ERROR] all retries failed"
