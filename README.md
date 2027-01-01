# CAD 图纸尺寸识别系统

系统结合本地 OCR、PDF 原生文字、OpenCV 几何检测、工程规则和按需大模型辅助，完成图纸中的尺寸识别、定位、气泡编号及结构化信息输出。

## 主要功能

- 支持 PDF 和常见图片格式，支持 PDF 多页预览与识别。
- 支持整页识别、矩形框选和自由框选。
- 识别尺寸值、公差、数量、尺寸类型及工程描述。
- 继承原图已有编号，为新增标注分配编号并绘制气泡。
- 按需借助大模型复核存疑信息、补充候选标注及完善工程描述。
- 支持中间识别过程查看、结果下载和批量识别。

最终结果以编号图和表格的形式展示。表格包含序号、类型、值、上公差、下公差、数量及描述七个字段。

## 系统架构

```mermaid
flowchart TD
    A[图纸上传与区域选择] --> B[统一识别流程]
    B --> C[OCR文字识别]
    B --> D[PDF文字与矢量信息提取]
    B --> E[OpenCV几何检测]
    C --> F[文字拼接与多源融合]
    D --> F
    E --> F
    F --> G[工程规则校验与本地补漏]
    G --> H[工程语义补充与按需模型辅助]
    H --> I[气泡编号与结果输出]
    I --> J[编号图与结构化表格]
```

该流程图表示系统主要功能之间的关系，具体执行分支以源码为准。

## 技术栈

| 技术 | 用途 |
| --- | --- |
| Python | 后端服务、识别调度及工程规则 |
| Flask、Jinja2 | 网页接口与模板渲染 |
| HTML、CSS、JavaScript | 前端布局、图纸预览及区域选择 |
| RapidOCR、ONNX Runtime | 图纸文字识别 |
| OpenCV、NumPy、Pillow | 图像处理、几何检测、坐标计算和标注绘制 |
| PyMuPDF | PDF 页面渲染、文字及矢量信息提取 |
| SciPy | 辅助数值计算 |
| 阿里云兼容 API | 按需大模型辅助 |

## 快速开始

建议使用 Windows 10/11 和 64 位 Python 3.10 或 3.11。将仓库下载或克隆至本地，在包含 web.py 的项目目录下打开 Windows CMD。

### 1. 安装依赖

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements_task1.txt -r requirements_task1_ocr.txt
```

如果已经有安装完整依赖的 Conda 或 Python 环境，可以直接激活并使用原环境，无需重复创建虚拟环境。

### 2. 配置大模型

运行配置程序：

```cmd
python setup_ai.py
```

按照提示填写 API 地址、模型名称及自己的 API Key。默认模型名称为 qwen4-max，实际使用时应填写账号支持的模型名称。

检查配置：

```cmd
python setup_ai.py --check
```

配置程序会生成本地 .env 文件。请勿将真实 API Key 上传到公开仓库。

### 3. 启动网页

```cmd
python web.py --check
python web.py
```

检查通过并启动服务后，浏览器访问：

[http://127.0.0.1:5001](http://127.0.0.1:5001)

如果 OCR 环境无法自动检测，可通过参数指定实际的 Python 解释器路径。例如，使用上述虚拟环境：

```cmd
python web.py --ocr-python "%CD%\.venv\Scripts\python.exe"
```

### 4. 网页使用

1. 上传需要识别的工程图纸。
2. 选择页码及识别范围。
3. 确认图像区域，开始混合识别。
4. 查看气泡编号图和结构化结果表格。
5. 打开中间识别过程，检查文字、几何、融合和辅助识别信息。
6. 按需下载编号图、JSON、表格或 CSV。

## 批量识别

批量识别与网页使用相同的识别主流程，无需提前启动网页。

```cmd
python batch_test.py --workers 2
```

在操作菜单中选择本地 OCR 加按需大模型辅助，再选择需要处理的图纸。资源不足时可将并行数改为 1。

也可以直接指定本地图纸目录：

```cmd
python batch_test.py "D:\your_drawings" --mode hybrid --workers 2
```

请将示例目录替换为实际图纸所在位置。指定 hybrid 模式意味着授权按需传输局部图像。

识别完成后，程序会在本地生成批量结果，供后续查看与下载。

## 项目结构

下表按照实际仓库源码划分模块。

| 文件或目录 | 主要作用 |
| --- | --- |
| web.py、app.py | 网页服务、上传、预览、选区及结果接口 |
| templates/、static/ | HTML 模板、JavaScript 交互及 CSS 样式 |
| pipeline.py | 统一识别流程与各模块调度 |
| ocr_engine.py | OCR、分块、旋转及局部复读 |
| pdf_extract.py | PDF 文字层及页面信息提取 |
| geometry_detector.py、vector_dim.py | 几何检测、矢量与栅格证据处理 |
| fusion.py、region_classifier.py | 文字拼接、多源融合及区域过滤 |
| engineering_rules.py、validate.py、recover.py | 工程规则、候选校验及本地补漏 |
| numbering.py、number_finish.py、document_numbering.py、bubble.py | 原编号关联、新增编号、跨页编号及气泡绘制 |
| description_angular.py、description_finish.py、description_relation.py、description_vector.py、semantic_finish.py | 工程描述与几何关系完善 |
| hybrid_assist.py、hybrid_candidates.py、hybrid_context.py、hybrid_fusion.py、hybrid_missing.py、hybrid_views.py | 大模型候选筛选、上下文构建、复核及结果融合 |
| setup_ai.py | 大模型接口配置 |
| runtime_evidence.py、stage_debug.py | 运行证据管理与中间过程可视化 |
| batch_test.py | 批量图纸识别及结果整理 |
| batch_eval.py | 独立评测工具（需另行准备评测数据，常规识别无需使用） |
| requirements_task1.txt、requirements_task1_ocr.txt | Python 依赖清单 |
| .gitignore | 忽略本地配置、缓存及运行生成的文件 |

## 使用说明

- 本仓库提供运行所需的源码及依赖清单，不附带原项目图纸、人工参考答案、历史测试结果及 API 密钥。
- 上传、预览、识别结果和批量结果等目录会在实际运行过程中按需生成。
- 大模型辅助仅在获得授权且满足调用条件时使用；请勿上传未经授权的图纸。
- 本项目用于本地演示与辅助识别，复杂标注和工程语义仍可能存在误差，重要工程信息需人工复核。
