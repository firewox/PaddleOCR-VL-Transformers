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
from configuration_paddleocr_vl import PaddleOCRVLConfig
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
    
    # 加载模型配置（新增）
    print("步骤0: 加载模型配置...")
    step0_start = time.time()
    
    # 从模型目录加载配置
    config = PaddleOCRVLConfig.from_pretrained(model_dir)
    
    # 打印关键配置信息
    print(f"模型配置信息:")
    print(f"  - 词汇表大小: {config.vocab_size}")
    print(f"  - 隐藏层维度: {config.hidden_size}")
    print(f"  - 层数: {config.num_hidden_layers}")
    print(f"  - 注意力头数: {config.num_attention_heads}")
    print(f"  - 最大位置编码: {config.max_position_embeddings}")
    print(f"  - 图像token ID: {config.image_token_id}")
    print(f"  - 视频token ID: {config.video_token_id}")
    
    # 视觉配置信息
    if hasattr(config, 'vision_config'):
        vision_config = config.vision_config
        print(f"  - 视觉配置:")
        print(f"    - 隐藏层维度: {vision_config.hidden_size}")
        print(f"    - 层数: {vision_config.num_hidden_layers}")
        print(f"    - 注意力头数: {vision_config.num_attention_heads}")
        print(f"    - 图像大小: {vision_config.image_size}")
        print(f"    - 补丁大小: {vision_config.patch_size}")
        print(f"    - 空间合并大小: {vision_config.spatial_merge_size}")
        print(f"    - 时间补丁大小: {vision_config.temporal_patch_size}")
    
    step0_time = time.time() - step0_start
    print(f"✓ 步骤0完成，耗时: {step0_time:.3f}秒\n")

    # 设备与精度
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"device={device}\ntorch_dtype={torch_dtype}\n")

    # 1) 加载 tokenizer / image_processor，并组装处理器
    print("步骤1: 加载tokenizer和image_processor...")
    step1_start = time.time()
    
    tokenizer = Qwen2TokenizerFast.from_pretrained(model_dir, use_fast=True)
    image_processor = SiglipImageProcessor.from_pretrained(model_dir)
    processor = PaddleOCRVLProcessor(image_processor=image_processor, tokenizer=tokenizer, config=config)
    
    step1_time = time.time() - step1_start
    print(f"✓ 步骤1完成，耗时: {step1_time:.3f}秒\n")

    # 2) 加载模型
    print("步骤2: 加载模型...")
    step2_start = time.time()
    
    model = PaddleOCRVLForConditionalGeneration.from_pretrained(
        model_dir,
        config=config,  # 使用加载的配置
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

    # 5) 模型推理（最关键的步骤）- 优化版本
    print("步骤5: 模型推理（包含预热和多次测量）...")
    
    # 5.1) 预热推理 - 消除首次运行的开销
    print("  5.1) 预热推理...")
    warmup_start = time.time()
    
    if device == "cuda":
        torch.cuda.synchronize()
    
    # 预热运行（结果不使用）
    with torch.no_grad():
        _ = model.generate(
            **inputs,
            max_new_tokens=32,  # 预热用较少token
            do_sample=False,
            use_cache=True,
        )
    
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()  # 清理缓存
    
    warmup_time = time.time() - warmup_start
    print(f"    预热完成，耗时: {warmup_time:.3f}秒")
    
    # 5.2) 正式推理 - 多次测量取平均值
    print("  5.2) 正式推理测量...")
    num_runs = 3  # 测量次数
    inference_times = []
    
    for i in range(num_runs):
        print(f"    第{i+1}次推理...")
        
        # 清理GPU缓存（如果使用GPU）
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        # 开始计时
        single_inference_start = time.time()
        
        # 推理
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                use_cache=True,
            )
        
        # 结束计时
        if device == "cuda":
            torch.cuda.synchronize()
        
        single_inference_time = time.time() - single_inference_start
        inference_times.append(single_inference_time)
        print(f"      第{i+1}次推理耗时: {single_inference_time:.3f}秒")
    
    # 计算统计信息
    avg_inference_time = sum(inference_times) / len(inference_times)
    min_inference_time = min(inference_times)
    max_inference_time = max(inference_times)
    
    # 计算标准差
    import math
    variance = sum((t - avg_inference_time) ** 2 for t in inference_times) / len(inference_times)
    std_dev = math.sqrt(variance)
    
    print(f"\n  推理时间统计:")
    print(f"    平均时间: {avg_inference_time:.3f}秒")
    print(f"    最快时间: {min_inference_time:.3f}秒")
    print(f"    最慢时间: {max_inference_time:.3f}秒")
    print(f"    标准差:   {std_dev:.3f}秒")
    print(f"    变异系数: {(std_dev/avg_inference_time)*100:.1f}%")
    print(f"✓ 步骤5完成，平均推理耗时: {avg_inference_time:.3f}秒\n")
    
    # 使用最后一次的输出结果
    inference_time = avg_inference_time  # 用于后续统计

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
    print("\n最终统计摘要")
    print("=" * 60)
    print(f"总执行时间: {total_time:.3f}秒")
    print(f"模型加载时间: {step1_time + step2_time:.3f}秒 ({((step1_time + step2_time)/total_time)*100:.1f}%)")
    print(f"输入处理时间: {step3_time + step4_time:.3f}秒 ({((step3_time + step4_time)/total_time)*100:.1f}%)")
    print(f"模型推理时间: {inference_time:.3f}秒 ({(inference_time/total_time)*100:.1f}%)")
    print(f"输出解码时间: {step6_time:.3f}秒 ({(step6_time/total_time)*100:.1f}%)")
    print(f"\n推理性能:")
    print(f"  - 平均推理时间: {avg_inference_time:.3f}秒")
    print(f"  - 最快推理时间: {min_inference_time:.3f}秒")
    print(f"  - 最慢推理时间: {max_inference_time:.3f}秒")
    print(f"  - 时间标准差: {std_dev:.3f}秒")
    print(f"  - 变异系数: {(std_dev/avg_inference_time)*100:.1f}%")
    print(f"\n模型配置信息:")
    print(f"  - 词汇表大小: {model.config.vocab_size}")
    print(f"  - 隐藏层维度: {model.config.hidden_size}")
    print(f"  - 层数: {model.config.num_hidden_layers}")
    print(f"  - 注意力头数: {model.config.num_attention_heads}")
    print(f"\n模型识别结果:")
    print(f"  - 输入图像: {test_image_path}")
    print(f"  - 识别文本: {texts[0]}")
    print(f"  - 推理次数: {num_runs}")
    print(f"  - 设备: {device}")
    print(f"  - 数据类型: {torch_dtype}")
    print("=" * 60)


if __name__ == "__main__":
    run_demo()