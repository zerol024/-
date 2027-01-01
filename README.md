# CAD 图纸尺寸识别系统

基于本地 OCR、PDF 原生文字与矢量几何、多源融合和大模型按需辅助的机械工程图纸尺寸识别 Demo。

## 功能

- 上传 PDF 或常见图像格式，支持 PDF 多页查看。
- 整页、矩形选区及自由选区识别，输出尺寸定位和气泡编号。
- 提取类型、数值、上下公差、数量与工程描述，支持原编号继承及新增编号。
- 本地 OCR 多方向识别、PDF 文字提取、几何检测、工程规则校验；大模型按需辅助存疑标注、工程描述与漏检候选。
- 网页查看中间识别阶段，导出编号图、JSON、表格及 CSV。
- 批量识别及可选独立评测。

## 运行环境

建议 Windows 10/11、Python 3.10 或 3.11（64 位）。已有可用的 Python OCR 环境可直接使用。

### 1. 安装依赖

在项目目录打开 CMD：

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements_task1.txt -r requirements_task1_ocr.txt
```

也可使用已有的 Conda 环境，并用 `--ocr-python` 指定 OCR 环境的 Python 解释器。

### 2. 配置模型

```bat
python setup_ai.py
python setup_ai.py --check
```

按提示填写你自己的阿里云 API Key 和可用的模型名称。默认配置名称为 qwen4-max，实际可用性取决于账户和接口。配置会写入本地 `.env`，不要提交该文件。也可复制 `.env.example` 到 `.env` 后手动填写。网页混合识别需要有效模型配置；按照程序提示授权局部图像传输。请只处理获授权的图纸，不向模型传输未经许可的材料。

### 3. 打开网页

```bat
python web.py --ocr-python "%CD%\.venv\Scripts\python.exe" --check
python web.py --ocr-python "%CD%\.venv\Scripts\python.exe"
```

已有环境也可以将参数替换成实际 OCR Python 路径。访问 http://127.0.0.1:5001 ，上传图纸、选择页码和识别范围、查看结果及下载文件。

服务仅绑定本机地址，不是面向公网的生产部署。

### 4. 批量识别（可选）

```bat
python batch_test.py "D:\your_drawings" --mode hybrid --workers 2 --ocr-python "%CD%\.venv\Scripts\python.exe"
```

默认测试全部 PDF 页；加 `--first-page` 只测试首页。
若已有同一图纸的 OCR 缓存，可设置 `CAD_REUSE_OCR=1`；陌生图建议设为 0。
评测脚本 `batch_eval.py` 与识别分离，需要自行准备合法、独立的参考数据（`batch_reference/reference.json`）。本仓库不附带原项目参考答案，缺少参考文件时仍可批量识别，但不会生成准确率。

## 系统架构

```text
上传、预览与选区（Flask + Jinja2 + JavaScript/CSS）
                    ↓
              统一识别调度
                    ↓
   OCR / PDF 原生文字 / OpenCV 几何检测
                    ↓
        文字拼接、区域过滤、多源融合
                    ↓
       原编号关联、工程校验、局部补漏与语义补充
                    ↓
     按需模型辅助（局部图像与已有识别证据）
                    ↓
        气泡编号、定位、结果表与中间过程
```

| 模块 | 文件及职责 |
|---|---|
| 网页 | `web.py`、`app.py`、`templates/`、`static/`：上传、预览、选区、结果展示 |
| 调度 | `pipeline.py`：组织各阶段 |
| 基础检测 | `ocr_engine.py`、`pdf_extract.py`、`geometry_detector.py`：OCR、文字层与几何候选 |
| 工程识别 | `region_classifier.py`、`fusion.py`、`engineering_rules.py`、`validate.py`、`recover.py`、`vector_dim.py`：区域分类、融合、规则、校验及补检 |
| 描述 | `semantic_finish.py`、`description_finish.py`、`description_vector.py`、`description_angular.py`、`description_relation.py`：基于文字和图线证据完善对象及位置关系 |
| 编号与定位 | `numbering.py`、`number_finish.py`、`document_numbering.py`、`bubble.py`：编号、气泡、定位及结果输出 |
| 混合识别 | `hybrid_assist.py`、`hybrid_candidates.py`、`hybrid_context.py`、`hybrid_fusion.py`、`hybrid_missing.py`、`hybrid_views.py`、`setup_ai.py`：按需复核、模型配置与证据约束 |
| 运行记录与评测 | `runtime_evidence.py`、`stage_debug.py`、`batch_test.py`、`batch_eval.py`：运行证据、阶段可视化、批量识别及独立评测 |

## 测试说明

在已有的38份工程图纸（55页、873个参考检测项）上，实际批测55页全部完成，输出873项；按现有参考匹配规则，结构字段匹配858项（98.28%），数值/内容匹配866项（99.20%）。累计实际识别墙钟耗时743.5秒（双路）、模型调用68次、已记录Token 88,508。结果项总数相等不代表逐项均正确。上述指标不包含逐项人工位置及描述语义验收，也不代表陌生图纸准确率。测试数据与输出属于独立评测资料，不随源码公开。

## 数据与权限

源码包不包含客户图纸、参考答案、个人配置、OCR缓存、识别输出、旧补丁及开发日志。上传文件和结果仅在本地运行时生成；授权云端辅助时会向配置的服务发送必要局部图像及上下文。请确认项目源码与图纸的发布权限后再决定仓库可见性。未预设开源许可证；许可证由项目权利人决定。
