import sys
import os
import time
import torch
from PIL import Image

# 将模型目录添加到 sys.path，以便 Python 能够找到相对导入的模块
model_dir = r"d:\05_modelscope_models\PaddlePaddle\PaddleOCR-VL\PaddleOCR-VL-0.9B"
if model_dir not in sys.path:
    sys.path.insert(0, model_dir)

# 引用你本地实现的类（非 Auto*）
from modeling_paddleocr_vl import PaddleOCRVLForConditionalGeneration
from processing_paddleocr_vl import PaddleOCRVLProcessor
from image_processing import SiglipImageProcessor
from transformers import Qwen2TokenizerFast  # 明确类名，非 AutoTokenizer


def run_demo():
    """
    运行PaddleOCR-VL演示，包含详细的时间测量
    """
    print("=" * 60)
    print("PaddleOCR-VL 时间性能测试")
    print("=" * 60)
    
    # 记录总开始时间
    total_start_time = time.time()
    
    model_dir = r"d:\05_modelscope_models\PaddlePaddle\PaddleOCR-VL\PaddleOCR-VL-0.9B"
    test_image_path = r"d:\05_modelscope_models\test_image.png"

    # 设备与精度
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"device={device}\ntorch_dtype={torch_dtype}\n")

    # 1) 加载 tokenizer / image_processor，并组装处理器
    print("步骤1: 加载tokenizer和image_processor...")
    step1_start = time.time()
    
    tokenizer = Qwen2TokenizerFast.from_pretrained(model_dir, use_fast=True)
    image_processor = SiglipImageProcessor.from_pretrained(model_dir)
    processor = PaddleOCRVLProcessor(image_processor=image_processor, tokenizer=tokenizer)
    
    step1_time = time.time() - step1_start
    print(f"✓ 步骤1完成，耗时: {step1_time:.3f}秒\n")

    # 2) 加载模型
    print("步骤2: 加载模型...")
    step2_start = time.time()
    
    model = PaddleOCRVLForConditionalGeneration.from_pretrained(
        model_dir,
        torch_dtype=torch_dtype,
    ).to(device)
    model.eval()
    
    step2_time = time.time() - step2_start
    print(f"✓ 步骤2完成，耗时: {step2_time:.3f}秒\n")

    # 3) 准备测试图片与文本
    print("步骤3: 准备输入数据...")
    step3_start = time.time()
    
    if not os.path.exists(test_image_path):
        raise FileNotFoundError(f"测试图片不存在: {test_image_path}")
    image = Image.open(test_image_path).convert("RGB")
    prompt = "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>请识别图片中的文本。"
    
    step3_time = time.time() - step3_start
    print(f"✓ 步骤3完成，耗时: {step3_time:.3f}秒\n")

    # 4) 处理输入
    print("步骤4: 处理输入数据...")
    step4_start = time.time()
    
    inputs = processor(images=image, text=prompt, return_tensors="pt")
    inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
    
    step4_time = time.time() - step4_start
    print(f"✓ 步骤4完成，耗时: {step4_time:.3f}秒\n")

    # 5) 模型推理（最关键的步骤）
    print("步骤5: 模型推理...")
    inference_start = time.time()
    
    # 如果是GPU，同步等待所有操作完成以获得准确时间
    if device == "cuda":
        torch.cuda.synchronize()
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False,
        use_cache=True,
    )
    
    # 再次同步以确保推理完成
    if device == "cuda":
        torch.cuda.synchronize()
    
    inference_time = time.time() - inference_start
    print(f"✓ 步骤5完成，推理耗时: {inference_time:.3f}秒\n")

    # 6) 解码输出
    print("步骤6: 解码输出...")
    step6_start = time.time()
    
    texts = processor.post_process_image_text_to_text(outputs, skip_special_tokens=True)
    
    step6_time = time.time() - step6_start
    print(f"✓ 步骤6完成，耗时: {step6_time:.3f}秒\n")

    # 计算总时间
    total_time = time.time() - total_start_time
    
    # 输出结果和时间统计
    print("=" * 60)
    print("模型输出结果:")
    print("=" * 60)
    print(texts[0])
    print("\n" + "=" * 60)
    print("时间统计:")
    print("=" * 60)
    print(f"步骤1 (加载tokenizer/processor): {step1_time:.3f}秒")
    print(f"步骤2 (加载模型):              {step2_time:.3f}秒")
    print(f"步骤3 (准备输入):              {step3_time:.3f}秒")
    print(f"步骤4 (处理输入):              {step4_time:.3f}秒")
    print(f"步骤5 (模型推理):              {inference_time:.3f}秒 ⭐")
    print(f"步骤6 (解码输出):              {step6_time:.3f}秒")
    print("-" * 60)
    print(f"总耗时:                       {total_time:.3f}秒")
    print(f"纯推理时间 (步骤5):            {inference_time:.3f}秒")
    print(f"模型加载时间 (步骤1+2):        {step1_time + step2_time:.3f}秒")
    print("=" * 60)
    # ... existing code ...


if __name__ == "__main__":
    # ... existing code ...
    run_demo()
    # ... existing code ...