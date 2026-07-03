import os
import re
import json
import base64
from io import BytesIO
from PIL import Image

_model_cache = {}

def _load_model(model_path, device_map):
    if model_path in _model_cache:
        return _model_cache[model_path]

    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration
    import torch

    print(f"Loading model: {model_path} ...")
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model_type = getattr(cfg, "model_type", "")
    ModelClass = Qwen3VLForConditionalGeneration if "qwen3" in model_type else Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = ModelClass.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.eval()
    _model_cache[model_path] = (model, processor)
    print(f"Model loaded: {model_path}")
    return model, processor


def _base64_to_pil(data_url):
    header, b64 = data_url.split(",", 1)
    return Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")


def _openai_messages_to_qwen(messages):
    """Convert OpenAI-format messages to Qwen2.5-VL transformers format."""
    result = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        if isinstance(content, str):
            result.append({"role": role, "content": content})
            continue

        new_content = []
        for part in content:
            if part["type"] == "text":
                new_content.append({"type": "text", "text": part["text"]})
            elif part["type"] == "image_url":
                pil = _base64_to_pil(part["image_url"]["url"])
                new_content.append({"type": "image", "image": pil})
        result.append({"role": role, "content": new_content})
    return result


class LocalQwenBackend:
    def __init__(self, model_path, device_map="auto"):
        self.model_path = model_path
        self.device_map = device_map

    def call(self, messages, model_name=None, temperature=0.0, max_tokens=512, **kwargs):
        import torch
        model, processor = _load_model(self.model_path, self.device_map)

        qwen_msgs = _openai_messages_to_qwen(messages)

        text = processor.apply_chat_template(
            qwen_msgs, tokenize=False, add_generation_prompt=True
        )

        images = []
        for msg in qwen_msgs:
            if isinstance(msg["content"], list):
                for part in msg["content"]:
                    if part["type"] == "image":
                        images.append(part["image"])

        inputs = processor(
            text=[text],
            images=images if images else None,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=(temperature > 0),
                temperature=temperature if temperature > 0 else None,
            )

        out_ids = generated_ids[:, inputs["input_ids"].shape[1]:]
        response = processor.batch_decode(out_ids, skip_special_tokens=False)[0]
        return response

    def parse_normalized_coordinates(self, response, image_width, image_height):
        if not response:
            return None
        try:
            if "<tool_call>" in response and "</tool_call>" in response:
                m = re.search(r"<tool_call>(.*?)</tool_call>", response, re.DOTALL)
                if m:
                    data = json.loads(m.group(1).strip())
                    coords = data.get("arguments", {}).get("coordinate", [])
                    if len(coords) == 2:
                        return [(float(coords[0]) / 1000.0) * image_width,
                                (float(coords[1]) / 1000.0) * image_height]

            m = re.search(r'"coordinate"\s*:\s*\[(\d+\.?\d*),\s*(\d+\.?\d*)\]', response)
            if m:
                return [(float(m.group(1)) / 1000.0) * image_width,
                        (float(m.group(2)) / 1000.0) * image_height]

            m = re.search(r'\[(\d+\.?\d*),\s*(\d+\.?\d*)\]', response)
            if m:
                x, y = float(m.group(1)), float(m.group(2))
                if x <= 1000 and y <= 1000:
                    return [(x / 1000.0) * image_width, (y / 1000.0) * image_height]

            print(f"⚠️ LocalQwen: parse failed: {response[:200]}")
            return None
        except Exception as e:
            print(f"⚠️ LocalQwen parse error: {e}")
            return None

    def parse_pixel_coordinates(self, response, image):
        iw, ih = image.size
        return self.parse_normalized_coordinates(response, iw, ih)


class LocalUITarsBackend:
    def __init__(self, model_path, device_map="auto"):
        self.model_path = model_path
        self.device_map = device_map

    def call(self, prompt, image, model_name=None, temperature=0.0, max_tokens=512, **kwargs):
        import torch
        model, processor = _load_model(self.model_path, self.device_map)

        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]}]

        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=[text],
            images=[image],
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
            )

        out_ids = generated_ids[:, inputs["input_ids"].shape[1]:]
        response = processor.batch_decode(out_ids, skip_special_tokens=True)[0]
        return response

    def parse_pixel_coordinates(self, response, image):
        if not response:
            return None
        for pattern in [
            r"start_box=['\"]?\((\d+),\s*(\d+)\)['\"]?",
            r"<point>(\d+)\s+(\d+)</point>",
            r'"coordinate"\s*:\s*\[(\d+),\s*(\d+)\]',
            r"[\(\[](\d+),\s*(\d+)[\)\]]",
        ]:
            m = re.search(pattern, response)
            if m:
                return [int(m.group(1)), int(m.group(2))]
        m = re.search(r"\b(\d{2,4})\s+(\d{2,4})\b", response)
        if m:
            return [int(m.group(1)), int(m.group(2))]
        print(f"⚠️ LocalUITars: parse failed: {response[:200]}")
        return None
