import os
import sys
import torch
from PIL import Image

# 将模型代码目录加入 Python 搜索路径，便于直接导入本地自定义类
MODEL_DIR = r"d:\05_modelscope_models\PaddlePaddle\PaddleOCR-VL\PaddleOCR-VL-0.9B"
sys.path.append(MODEL_DIR)

from transformers import Qwen2TokenizerFast
from processing_paddleocr_vl import PaddleOCRVLProcessor
from image_processing import SiglipImageProcessor
from modeling_paddleocr_vl import PaddleOCRVLForConditionalGeneration

def main():
    # 设备与数据类型设置：GPU 优先 bfloat16；CPU 使用 float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    print(f"\n\ndevice={device}\ntorch_dtype={torch_dtype}\n\n\n")

    # 1) 加载 tokenizer / image_processor，并组装处理器
    tokenizer = Qwen2TokenizerFast.from_pretrained(MODEL_DIR, use_fast=True)
    image_processor = SiglipImageProcessor.from_pretrained(MODEL_DIR)
    processor = PaddleOCRVLProcessor(image_processor=image_processor, tokenizer=tokenizer)

    # 2) 加载模型权重
    model = PaddleOCRVLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch_dtype,
    ).to(device)
    model.eval()

    # 3) 准备测试图片与文本（包含视觉标记）
    image_path = r"d:\05_modelscope_models\test_image.png"
    image = Image.open(image_path).convert("RGB")

    # 文本中包含视觉标记，处理器会自动展开 <|IMAGE_PLACEHOLDER|> 为图像网格对应的 token 数
    prompt = "User: <|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>请把图像中的文字完整地识别出来。\nAssistant:"

    # 4) 通过处理器做多模态打包（文本 + 图像）
    inputs = processor(images=image, text=prompt, return_tensors="pt")

    # 将张量移动到设备
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            inputs[k] = v.to(device)

    # 5) 生成输出（模型内部会在首步注入视觉特征，并自动计算三维 RoPE 位置）
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,   # 关闭采样，结果更稳定
            num_beams=1,
        )

    # 6) 解码输出文本
    output_texts = processor.post_process_image_text_to_text(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )

    print("模型输出：")
    for i, text in enumerate(output_texts):
        print(f"[{i}] {text}")

if __name__ == "__main__":
    main()