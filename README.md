

---
license: apache-2.0
pipeline_tag: image-text-to-text
tags:
- ERNIE4.5
- PaddlePaddle
- image-to-text
- ocr
- document-parse
- layout
- table
- formula
- chart
base_model: baidu/ERNIE-4.5-0.3B-Paddle
language:
- en
- zh
- multilingual
---

<div align="center">

⚡ **纯 Transformer 实现 | 轻量级 Demo | 研究友好** ⚡

**本项目特点：**
- ✅ **仅使用 Transformers 库** - 不依赖百度官方 PaddleOCR 包，避免黑盒依赖
- ✅ **直接使用官方模型结构文件** - 基于原生 PyTorch/Transformers 实现
- ✅ **轻量级研究环境** - 专注于 PaddleOCR-VL-0.9B 模型本身的研究和实验
- ✅ **透明可控** - 所有模型加载和推理过程完全可见，便于调试和学习

**与官方方式对比：**
| 特性 | 本项目方式 | 官方 PaddleOCR 包 |
|------|------------|-------------------|
| 依赖项 | 仅 Transformers + PyTorch | PaddlePaddle + PaddleOCR + 多个依赖 |
| 包大小 | ~500MB | ~2-3GB |
| 透明度 | 完全透明 | 黑盒封装 |
| 研究友好 | ✅ 便于学习和修改 | ❌ 难以深入理解 |
| 部署简单 | ✅ 直接运行 | ❌ 需要复杂配置 |

</div>

<div align="center">


<h1 align="center">

PaddleOCR-VL: Boosting Multilingual Document Parsing via a 0.9B Ultra-Compact Vision-Language Model

</h1>

[![repo](https://img.shields.io/github/stars/PaddlePaddle/PaddleOCR?color=ccf)](https://github.com/PaddlePaddle/PaddleOCR)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-black.svg?logo=data:image/png;base64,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&labelColor=white)](https://huggingface.co/PaddlePaddle/PaddleOCR-VL)
[![ModelScope](https://img.shields.io/badge/ModelScope-black?logo=data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMjIzIiBoZWlnaHQ9IjIwMCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KCiA8Zz4KICA8dGl0bGU+TGF5ZXIgMTwvdGl0bGU+CiAgPHBhdGggaWQ9InN2Z18xNCIgZmlsbD0iIzYyNGFmZiIgZD0ibTAsODkuODRsMjUuNjUsMGwwLDI1LjY0OTk5bC0yNS42NSwwbDAsLTI1LjY0OTk5eiIvPgogIDxwYXRoIGlkPSJzdmdfMTUiIGZpbGw9IiM2MjRhZmYiIGQ9Im05OS4xNCwxMTUuNDlsMjUuNjUsMGwwLDI1LjY1bC0yNS42NSwwbDAsLTI1LjY1eiIvPgogIDxwYXRoIGlkPSJzdmdfMTYiIGZpbGw9IiM2MjRhZmYiIGQ9Im0xNzYuMDksMTQxLjE0bC0yNS42NDk5OSwwbDAsMjIuMTlsNDcuODQsMGwwLC00Ny44NGwtMjIuMTksMGwwLDI1LjY1eiIvPgogIDxwYXRoIGlkPSJzdmdfMTciIGZpbGw9IiMzNmNmZDEiIGQ9Im0xMjQuNzksODkuODRsMjUuNjUsMGwwLDI1LjY0OTk5bC0yNS42NSwwbDAsLTI1LjY0OTk5eiIvPgogIDxwYXRoIGlkPSJzdmdfMTgiIGZpbGw9IiMzNmNmZDEiIGQ9Im0wLDY0LjE5bDI1LjY1LDBsMCwyNS42NWwtMjUuNjUsMGwwLC0yNS42NXoiLz4KICA8cGF0aCBpZD0ic3ZnXzE5IiBmaWxsPSIjNjI0YWZmIiBkPSJtMTk4LjI4LDg5Ljg0bDI1LjY0OTk5LDBsMCwyNS42NDk5OWwtMjUuNjQ5OTksMGwwLC0yNS42NDk5OXoiLz4KICA8cGF0aCBpZD0ic3ZnXzIwIiBmaWxsPSIjMzZjZmQxIiBkPSJtMTk4LjI4LDY0LjE5bDI1LjY0OTk5LDBsMCwyNS42NWwtMjUuNjQ5OTksMGwwLC0yNS42NXoiLz4KICA8cGF0aCBpZD0ic3ZnXzIxIiBmaWxsPSIjNjI0YWZmIiBkPSJtMTUwLjQ0LDQybDAsMjIuMTlsMjUuNjQ5OTksMGwwLDI1LjY1bDIyLjE5LDBsMCwtNDcuODRsLTQ3Ljg0LDB6Ii8+CiAgPHBhdGggaWQ9InN2Z18yMiIgZmlsbD0iIzM2Y2ZkMSIgZD0ibTczLjQ5LDg5Ljg0bDI1LjY1LDBsMCwyNS42NDk5OWwtMjUuNjUsMGwwLC0yNS42NDk5OXoiLz4KICA8cGF0aCBpZD0ic3ZnXzIzIiBmaWxsPSIjNjI0YWZmIiBkPSJtNDcuODQsNjQuMTlsMjUuNjUsMGwwLC0yMi4xOWwtNDcuODQsMGwwLDQ3Ljg0bDIyLjE5LDBsMCwtMjUuNjV6Ii8+CiAgPHBhdGggaWQ9InN2Z18yNCIgZmlsbD0iIzYyNGFmZiIgZD0ibTQ3Ljg0LDExNS40OWwtMjIuMTksMGwwLDQ3Ljg0bDQ3Ljg0LDBsMCwtMjIuMTlsLTI1LjY1LDBsMCwtMjUuNjV6Ii8+CiA8L2c+Cjwvc3ZnPg==&labelColor=white)](https://modelscope.cn/models/PaddlePaddle/PaddleOCR-VL)
[![HuggingFace](https://img.shields.io/badge/Demo_on_HuggingFace-black.svg?logo=data:image/png;base64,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&labelColor=white)](https://huggingface.co/spaces/PaddlePaddle/PaddleOCR-VL_Online_Demo)
[![ModelScope](https://img.shields.io/badge/Demo_on_ModelScope-black?logo=data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMjIzIiBoZWlnaHQ9IjIwMCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KCiA8Zz4KICA8dGl0bGU+TGF5ZXIgMTwvdGl0bGU+CiAgPHBhdGggaWQ9InN2Z18xNCIgZmlsbD0iIzYyNGFmZiIgZD0ibTAsODkuODRsMjUuNjUsMGwwLDI1LjY0OTk5bC0yNS42NSwwbDAsLTI1LjY0OTk5eiIvPgogIDxwYXRoIGlkPSJzdmdfMTUiIGZpbGw9IiM2MjRhZmYiIGQ9Im05OS4xNCwxMTUuNDlsMjUuNjUsMGwwLDI1LjY1bC0yNS42NSwwbDAsLTI1LjY1eiIvPgogIDxwYXRoIGlkPSJzdmdfMTYiIGZpbGw9IiM2MjRhZmYiIGQ9Im0xNzYuMDksMTQxLjE0bC0yNS42NDk5OSwwbDAsMjIuMTlsNDcuODQsMGwwLC00Ny44NGwtMjIuMTksMGwwLDI1LjY1eiIvPgogIDxwYXRoIGlkPSJzdmdfMTciIGZpbGw9IiMzNmNmZDEiIGQ9Im0xMjQuNzksODkuODRsMjUuNjUsMGwwLDI1LjY0OTk5bC0yNS42NSwwbDAsLTI1LjY0OTk5eiIvPgogIDxwYXRoIGlkPSJzdmdfMTgiIGZpbGw9IiMzNmNmZDEiIGQ9Im0wLDY0LjE5bDI1LjY1LDBsMCwyNS42NWwtMjUuNjUsMGwwLC0yNS42NXoiLz4KICA8cGF0aCBpZD0ic3ZnXzE5IiBmaWxsPSIjNjI0YWZmIiBkPSJtMTk4LjI4LDg5Ljg0bDI1LjY0OTk5LDBsMCwyNS42NDk5OWwtMjUuNjQ5OTksMGwwLC0yNS42NDk5OXoiLz4KICA8cGF0aCBpZD0ic3ZnXzIwIiBmaWxsPSIjMzZjZmQxIiBkPSJtMTk4LjI4LDY0LjE5bDI1LjY0OTk5LDBsMCwyNS42NWwtMjUuNjQ5OTksMGwwLC0yNS42NXoiLz4KICA8cGF0aCBpZD0ic3ZnXzIxIiBmaWxsPSIjNjI0YWZmIiBkPSJtMTUwLjQ0LDQybDAsMjIuMTlsMjUuNjQ5OTksMGwwLDI1LjY1bDIyLjE5LDBsMCwtNDcuODRsLTQ3Ljg0LDB6Ii8+CiAgPHBhdGggaWQ9InN2Z18yMiIgZmlsbD0iIzM2Y2ZkMSIgZD0ibTczLjQ5LDg5Ljg0bDI1LjY1LDBsMCwyNS42NDk5OWwtMjUuNjUsMGwwLC0yNS42NDk5OXoiLz4KICA8cGF0aCBpZD0ic3ZnXzIzIiBmaWxsPSIjNjI0YWZmIiBkPSJtNDcuODQsNjQuMTlsMjUuNjUsMGwwLC0yMi4xOWwtNDcuODQsMGwwLDQ3Ljg0bDIyLjE5LDBsMCwtMjUuNjV6Ii8+CiAgPHBhdGggaWQ9InN2Z18yNCIgZmlsbD0iIzYyNGFmZiIgZD0ibTQ3Ljg0LDExNS40OWwtMjIuMTksMGwwLDQ3Ljg0bDQ3Ljg0LDBsMCwtMjIuMTlsLTI1LjY1LDBsMCwtMjUuNjV6Ii8+CiA8L2c+Cjwvc3ZnPg==&labelColor=white)](https://modelscope.cn/studios/PaddlePaddle/PaddleOCR-VL_Online_Demo/summary)
[![Discord](https://img.shields.io/badge/Discord-ERNIE-5865F2?logo=discord&logoColor=white)](https://discord.gg/JPmZXDsEEK)
[![X](https://img.shields.io/badge/X-PaddlePaddle-6080F0)](https://x.com/PaddlePaddle)
[![License](https://img.shields.io/badge/license-Apache_2.0-green)](./LICENSE)

**🔥 本项目 Demo**: [轻量级实现](./PaddleOCR-VL-0.9B/paddleocr_vl_1.py)

</div>

<div align="center">
<img src="./imgs/allmetric.png" width="800"/>
</div>

## Introduction

**PaddleOCR-VL** 是一个专为文档解析设计的视觉语言模型。本项目提供了 PaddleOCR-VL-0.9B 模型的**纯 Transformer 实现**，仅使用 PyTorch 和 Transformers 库，无需百度官方 PaddleOCR 包。

### **本项目的独特价值**

🔬 **研究导向的实现**：本项目提供了 PaddleOCR-VL-0.9B 模型的纯 Transformer 实现，专为研究人员和开发者设计，旨在：

- **深入理解模型架构** - 通过直接使用官方模型结构文件，完整展示模型的工作原理
- **最小化依赖** - 仅依赖 PyTorch 和 Transformers，避免复杂的 PaddlePaddle 生态依赖
- **完全透明** - 所有推理步骤可见，便于调试、分析和优化
- **教学友好** - 清晰的代码结构，适合学习和教学使用
- **灵活扩展** - 易于修改和扩展，支持自定义实验和研究

🎯 **适用人群**：
- 计算机视觉和自然语言处理研究人员
- 文档理解和 OCR 技术开发者  
- 深度学习模型优化工程师
- 高校师生和算法学习者
- 需要轻量级部署方案的企业开发者

### **核心优势**

🔧 **纯 Transformer 实现**：
- 仅使用 PyTorch + Transformers，零 PaddlePaddle 依赖
- 直接使用官方模型结构文件，完全透明可控
- 内置详细性能监控和时间统计
- 代码简洁，易于理解和修改

🎯 **专为研究设计**：
- 清晰的架构展示，便于学习 VLM 原理
- 支持自定义推理流程
- 轻量级环境配置
- 教学友好的代码结构




## Usage

**🚀 快速开始 - 零依赖黑盒，直接使用 Transformers**

```bash
# 仅需基础依赖
git clone https://github.com/your-repo/paddleocr-vl-transformers.git
cd paddleocr-vl-transformers
pip install torch transformers pillow numpy

# 直接运行轻量级 Demo
python paddleocr_vl_1.py
```

**核心优势：**
- 📦 **零 PaddlePaddle 依赖** - 仅使用 PyTorch + Transformers
- 🔍 **完全透明** - 模型加载、推理过程完全可见
- 🛠️ **易于调试** - 直接访问模型内部结构和参数
- 📊 **性能监控** - 内置详细的推理时间统计
- 🔧 **可定制性强** - 易于修改和扩展模型行为

**适用场景：**
- ✅ 学术研究和技术探索
- ✅ 模型性能分析和优化
- ✅ 自定义推理流程开发
- ✅ 教学和学习目的

## 🚀 快速开始指南

### 环境准备

```bash
# 创建虚拟环境（推荐）
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate  # Windows

# 安装基础依赖
pip install torch torchvision transformers pillow numpy safetensors
```

### 第一步：下载模型

**方式一：从 ModelScope 下载（推荐）**
```bash
 访问 ModelScope 模型页面下载完整模型
 链接：https://www.modelscope.cn/models/PaddlePaddle/PaddleOCR-VL/summary
 点击"下载模型"按钮获取完整模型文件
```
```

**模型文件结构：**
下载后的模型文件包含：
- `model.safetensors`: 模型权重文件
- `config.json`: 模型配置文件
- `tokenizer.json`: 分词器配置
- `preprocessor_config.json`: 图像预处理器配置
- `generation_config.json`: 生成配置

**注意：** 请将下载的模型文件放置在 `PaddleOCR-VL-0.9B/` 目录中

### 第二步：运行 Demo

```bash
cd PaddleOCR-VL-0.9B
python paddleocr_vl_1.py
```

**预期输出：**
```
============================================================
PaddleOCR-VL 时间性能测试
============================================================
步骤0: 加载模型配置...
模型配置信息:
  - 词汇表大小: 32000
  - 隐藏层维度: 1024
  - 层数: 24
  - 注意力头数: 16
  - 最大位置编码: 8192
...
识别结果: [您的图像识别结果]
```

### 第三步：自定义使用

```python
from paddleocr_vl_1 import run_demo

# 修改测试图像路径
test_image_path = "path/to/your/image.png"

# 运行推理
run_demo()
```

---

## 🔧 技术实现细节

### 本项目架构（纯 Transformer 实现）

```
PaddleOCR-VL-0.9B/
├── configuration_paddleocr_vl.py    # 模型配置定义
├── modeling_paddleocr_vl.py         # 核心模型架构
├── processing_paddleocr_vl.py       # 多模态处理器
├── image_processing.py              # 视觉编码器
├── paddleocr_vl_1.py                # 轻量级 Demo 脚本
└── ...                             # 模型权重文件
```

**实现原理：**
1. **配置驱动** - 使用 `PaddleOCRVLConfig` 统一管理模型参数
2. **模块化设计** - 分离视觉编码、文本处理、模型推理等组件
3. **原生 PyTorch** - 完全基于 PyTorch 张量操作，无 PaddlePaddle 依赖
4. **透明推理** - 每个步骤都可追踪和调试

### 与官方实现的对比

| 方面 | 本项目实现 | 官方 PaddleOCR 包 |
|------|------------|-------------------|
| **依赖框架** | PyTorch + Transformers | PaddlePaddle + 多个依赖 |
| **模型加载** | 直接加载 safetensors 权重 | 通过 Paddle 引擎加载 |
| **推理过程** | 完全可见，可自定义 | 黑盒封装 |
| **性能监控** | 内置详细时间统计 | 有限的性能信息 |
| **错误调试** | 易于定位和修复 | 难以深入调试 |
| **扩展性** | 易于修改和扩展 | 受限于框架接口 |

### 📁 核心文件说明

**`paddleocr_vl_1.py`** - 主 Demo 脚本，包含：
- 模型配置加载和验证
- 图像处理器和分词器初始化
- 完整的推理流程和时间统计
- 详细的性能分析报告

**`configuration_paddleocr_vl.py`** - 模型配置定义：
- `PaddleOCRVLConfig`: 主模型配置类
- `PaddleOCRVisionConfig`: 视觉编码器配置
- 支持从预训练模型自动加载配置

**`modeling_paddleocr_vl.py`** - 核心模型架构：
- `PaddleOCRVLForConditionalGeneration`: 主模型类
- 集成视觉编码器和语言模型
- 支持动态分辨率图像处理

**`processing_paddleocr_vl.py`** - 多模态处理器：
- `PaddleOCRVLProcessor`: 统一处理图像和文本输入
- 集成 `SiglipImageProcessor` 和 `Qwen2TokenizerFast`
- 支持批量处理和多种输入格式

**`image_processing.py`** - 视觉编码器：
- `SiglipImageProcessor`: 基于 SIGLIP 的图像处理
- 支持 NaViT 风格的动态分辨率
- 专为文档图像优化

---

## Performance

### Page-Level Document Parsing 


#### 1. OmniDocBench v1.5

##### PaddleOCR-VL achieves SOTA performance for overall, text, formula, tables and reading order on OmniDocBench v1.5

<div align="center">
<img src="./imgs/omni15.png" width="800"/>
</div>



####  2. OmniDocBench v1.0

##### PaddleOCR-VL achieves SOTA performance for almost all metrics of overall, text, formula, tables and reading order on OmniDocBench v1.0


<div align="center">
<img src="./imgs/omni10.png" width="800"/>
</div>


> **Notes:** 
> - The metrics are from [MinerU](https://github.com/opendatalab/MinerU), [OmniDocBench](https://github.com/opendatalab/OmniDocBench), and our own internal evaluations.


### Element-level Recognition  

#### 1. Text

**Comparison of OmniDocBench-OCR-block Performance**

PaddleOCR-VL’s robust and versatile capability in handling diverse document types, establishing it as the leading method in the OmniDocBench-OCR-block performance evaluation. 

<div align="center">
<img src="./imgs/omnibenchocr.png" width="800"/>
</div>


**Comparison of In-house-OCR Performance**

In-house-OCR provides a evaluation of performance across multiple languages and text types. Our model demonstrates outstanding accuracy with the lowest edit distances in all evaluated scripts.

<div align="center">
<img src="./imgs/inhouseocr.png" width="800"/>
</div>



#### 2. Table

**Comparison of In-house-Table Performance**

Our self-built evaluation set contains diverse types of table images, such as Chinese, English, mixed Chinese-English, and tables with various characteristics like full, partial, or no borders, book/manual formats, lists, academic papers, merged cells, as well as low-quality, watermarked, etc. PaddleOCR-VL achieves remarkable performance across all categories.

<div align="center">
<img src="./imgs/inhousetable.png" width="600"/>
</div>

#### 3. Formula

**Comparison of In-house-Formula Performance**

In-house-Formula evaluation set contains simple prints, complex prints, camera scans, and handwritten formulas. PaddleOCR-VL demonstrates the best performance in every category.

<div align="center">
<img src="./imgs/inhouse-formula.png" width="500"/>
</div>


#### 4. Chart

**Comparison of In-house-Chart Performance**

The evaluation set is broadly categorized into 11 chart categories, including bar-line hybrid, pie, 100% stacked bar, area, bar, bubble, histogram, line, scatterplot, stacked area, and stacked bar. PaddleOCR-VL not only outperforms expert OCR VLMs but also surpasses some 72B-level multimodal language models.

<div align="center">
<img src="./imgs/inhousechart.png" width="400"/>
</div>






## Visualization


### Comprehensive Document Parsing

<div align="center">
<img src="./imgs/overview1.jpg" width="600"/>
<img src="./imgs/overview2.jpg" width="600"/>
<img src="./imgs/overview3.jpg" width="600"/>
<img src="./imgs/overview4.jpg" width="600"/>
</div>


### Text

<div align="center">
<img src="./imgs/text_english_arabic.jpg" width="300" style="display: inline-block;"/>
<img src="./imgs/text_handwriting_02.jpg" width="300" style="display: inline-block;"/>
</div>


### Table

<div align="center">
<img src="./imgs/table_01.jpg" width="300" style="display: inline-block;"/>
<img src="./imgs/table_02.jpg" width="300" style="display: inline-block;"/>
</div>


### Formula

<div align="center">
<img src="./imgs/formula_EN.jpg" width="300" style="display: inline-block;"/>
<img src="./imgs/formula_ZH.jpg" width="300" style="display: inline-block;"/>
</div>


### Chart

<div align="center">
  <img src="./imgs/chart_01.jpg" width="300" style="display: inline-block;"/>
  <img src="./imgs/chart_02.jpg" width="300" style="display: inline-block;"/>
</div>


## ⚠️ 重要说明

### 本项目定位

🔬 **研究教育目的**：本项目专注于 PaddleOCR-VL-0.9B 模型的技术研究和教育用途，提供：

- **透明的模型实现** - 直接展示模型架构和工作原理
- **轻量级依赖** - 最小化外部依赖，便于环境配置
- **详细的性能分析** - 内置时间统计和性能监控
- **可定制的推理流程** - 支持自定义修改和扩展

### 与官方实现的关系

⚖️ **互补而非替代**：
- 本项目 **不等同于** 百度官方的 PaddleOCR 实现
- 官方 PaddleOCR 包提供更完整的生态系统和生产环境支持
- 本项目适合 **研究、学习、实验** 场景
- 生产环境建议考虑官方实现以获得完整功能和技术支持

### 使用建议

📋 **适用场景**：
- ✅ 学术论文和技术研究
- ✅ 模型架构理解和分析
- ✅ 性能基准测试和优化
- ✅ 教学演示和学习实践
- ✅ 轻量级部署和原型开发

🚫 **不适用场景**：
- ❌ 大规模生产环境部署
- ❌ 需要完整 PaddleOCR 生态的项目
- ❌ 对稳定性和兼容性要求极高的应用

---


## Acknowledgments

We would like to thank [ERNIE](https://github.com/PaddlePaddle/ERNIE), [Keye](https://github.com/Kwai-Keye/Keye), [MinerU](https://github.com/opendatalab/MinerU), [OmniDocBench](https://github.com/opendatalab/OmniDocBench) for providing valuable code, model weights and benchmarks. We also appreciate everyone's contribution to this open-source project!
