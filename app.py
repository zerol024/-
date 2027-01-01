from flask import Flask, render_template, request, send_from_directory, jsonify, url_for, redirect
from pathlib import Path
from uuid import uuid4
from PIL import Image, ImageOps, ImageDraw
import pymupdf
import math
import re
from threading import Lock
# 仅保留纯本地网页所需接口；不加载旧大模型服务。
SERVICE_VERSION = 'Local Demo'
MODELS = ()
DEFAULT_MODEL = ''

recognition_lock = Lock()

# 创建 Flask 应用
app = Flask(__name__)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

@app.route('/service-version')
def service_version():
    response = jsonify(service_version=SERVICE_VERSION)
    response.headers['Cache-Control'] = 'no-store'
    return response

# 获取项目所在目录
BASE_DIR = Path(__file__).resolve().parent

# 设置文件保存目录
UPLOAD_FOLDER = BASE_DIR / "uploads"
PREVIEW_FOLDER = BASE_DIR / "previews"
CROP_FOLDER = BASE_DIR / "crops"

# 自动创建文件夹
UPLOAD_FOLDER.mkdir(exist_ok=True)
PREVIEW_FOLDER.mkdir(exist_ok=True)
CROP_FOLDER.mkdir(exist_ok=True)

# 限制单次上传请求大小为 50 MB
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

# 支持的图纸文件格式
ALLOWED_EXTENSIONS = {
    ".pdf", ".jpg", ".jpeg", ".png", ".tif", ".tiff"
}


# 图纸格式转换函数
def create_preview(file_path, preview_path):

    extension = file_path.suffix.lower()

    # PDF 图纸转换
    if extension == ".pdf":

        with pymupdf.open(file_path) as doc:

            # 获取 PDF 第一页
            page = doc[0]

            # 将 PDF 页面渲染为高清图片
            pix = page.get_pixmap(dpi=200)

            # 保存为 PNG
            pix.save(preview_path)

    # 普通图片及 TIF 图纸转换
    else:

        with Image.open(file_path) as img:

            # 修正图片方向
            img = ImageOps.exif_transpose(img)

            # 转换为 RGB 格式
            img = img.convert("RGB")

            # 保存为 PNG
            img.save(preview_path, format="PNG")

# ========================================
# 检查坐标是否合法
# ========================================

def check_number(value):

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError("选区坐标无效")

    return value


# ========================================
# 矩形区域裁剪
# ========================================

def crop_rectangle(image, selection):

    x = check_number(selection.get("x"))
    y = check_number(selection.get("y"))

    width = check_number(selection.get("width"))
    height = check_number(selection.get("height"))

    # 检查选区宽高及边界
    if (
        width <= 0
        or height <= 0
        or x < 0
        or y < 0
        or x + width > image.width
        or y + height > image.height
    ):
        raise ValueError("矩形选区超出图纸范围或无效")

    # 计算矩形边界
    left = math.floor(x)
    top = math.floor(y)

    right = math.ceil(x + width)
    bottom = math.ceil(y + height)

    # 裁剪原始图像
    cropped_image = image.crop(
        (left, top, right, bottom)
    )

    return cropped_image


# ========================================
# 不规则区域裁剪及掩膜处理
# ========================================

def crop_free_selection(image, points):

    # 检查路径点数量
    if (
        not isinstance(points, list)
        or len(points) < 3
        or len(points) > 50000
    ):
        raise ValueError("自由选区路径点数量无效")

    coordinates = []

    # 获取全部路径坐标
    for point in points:

        if not isinstance(point, dict):
            raise ValueError("路径点格式无效")

        x = check_number(point.get("x"))
        y = check_number(point.get("y"))

        # 检查坐标是否位于图纸范围内
        if (
            x < 0
            or y < 0
            or x > image.width
            or y > image.height
        ):
            raise ValueError("自由选区超出图纸范围")

        coordinates.append((x, y))

    # 计算外接矩形边界
    left = math.floor(
        min(point[0] for point in coordinates)
    )

    top = math.floor(
        min(point[1] for point in coordinates)
    )

    right = math.ceil(
        max(point[0] for point in coordinates)
    )

    bottom = math.ceil(
        max(point[1] for point in coordinates)
    )

    if right <= left or bottom <= top:
        raise ValueError("自由选区无效")

    # 检查多边形面积
    area = 0

    for i in range(len(coordinates)):

        a = coordinates[i]
        b = coordinates[(i + 1) % len(coordinates)]

        area += a[0] * b[1] - b[0] * a[1]

    if abs(area) / 2 < 1:
        raise ValueError("自由选区面积过小")

    # 第一步：按照外接矩形裁剪
    cropped_image = image.crop(
        (left, top, right, bottom)
    )

    # 第二步：将原图坐标转换为局部坐标
    local_points = []

    for x, y in coordinates:

        local_points.append(
            (x - left, y - top)
        )

    # 第三步：创建黑色掩膜
    mask = Image.new(
        "L",
        cropped_image.size,
        0
    )

    # 第四步：在掩膜中绘制白色多边形
    draw = ImageDraw.Draw(mask)

    draw.polygon(
        local_points,
        fill=255
    )

    # 第五步：创建白色背景
    background = Image.new(
        "RGB",
        cropped_image.size,
        "white"
    )

    # 第六步：根据掩膜合成最终图片
    result = Image.composite(
        cropped_image,
        background,
        mask
    )

    return result

# 首页路由
@app.route("/")
def index():
    # 上传后转为 GET，刷新页面不重复提交上传表单。
    preview_name = request.args.get("preview_name", "")
    if re.fullmatch(r"[0-9a-f]{32}\.png", preview_name) and (PREVIEW_FOLDER / preview_name).is_file():
        return render_template("index.html", original_name=request.args.get("original_name", "图纸"),
                               preview_name=preview_name, models=MODELS, default_model=DEFAULT_MODEL)
    return render_template("index.html")


# 文件上传路由
@app.route("/upload", methods=["POST"])
def upload():

    # 获取网页提交的文件
    file = request.files.get("drawing")

    # 检查是否选择文件
    if file is None or file.filename == "":
        return "请选择需要上传的图纸！", 400

    # 获取文件扩展名
    extension = Path(file.filename).suffix.lower()

    # 检查文件格式
    if extension not in ALLOWED_EXTENSIONS:
        return "不支持该文件格式！", 400

    # 生成唯一文件标识
    file_id = uuid4().hex

    # 设置上传文件名称及路径
    filename = file_id + extension
    file_path = UPLOAD_FOLDER / filename

    # 设置预览图片名称及路径
    preview_name = file_id + ".png"
    preview_path = PREVIEW_FOLDER / preview_name

    # 保存上传文件并生成预览图片
    try:

        file.save(file_path)

        create_preview(file_path, preview_path)

    except Exception as e:

        app.logger.exception("图纸转换失败")
        return "图纸读取或转换失败，请检查文件。", 400

    # 返回网页并传递图纸信息
    return redirect(url_for("index", original_name=file.filename, preview_name=preview_name), code=303)


# 预览图片访问路由
@app.route("/preview/<filename>")
def preview(filename):

    return send_from_directory(
        PREVIEW_FOLDER,
        filename
    )
# ========================================
# 接收前端选区并裁剪图像
# ========================================

@app.route("/crop", methods=["POST"])
def crop():

    # 接收前端发送的 JSON 数据
    data = request.get_json(silent=True)

    if not isinstance(data, dict):

        return jsonify({
            "success": False,
            "message": "未收到有效的选区数据"
        }), 400

    # 获取图纸名称和选区类型
    preview_name = data.get("preview_name")
    selection_type = data.get("type")

    # 检查预览图片文件名
    if (
        not isinstance(preview_name, str)
        or not re.fullmatch(
            r"[0-9a-f]{32}\.png",
            preview_name
        )
    ):

        return jsonify({
            "success": False,
            "message": "图纸文件名无效"
        }), 400

    # 获取完整预览图像路径
    preview_path = PREVIEW_FOLDER / preview_name

    # 检查图像是否存在
    if not preview_path.is_file():

        return jsonify({
            "success": False,
            "message": "未找到对应的图纸"
        }), 404

    try:

        # 打开原始分辨率的预览图片
        with Image.open(preview_path) as source:

            image = source.convert("RGB")

        # 根据选区类型选择裁剪方式
        if selection_type == "rect":

            selection = data.get("selection")

            if not isinstance(selection, dict):
                raise ValueError("矩形选区数据无效")

            result = crop_rectangle(
                image,
                selection
            )

        elif selection_type == "free":

            points = data.get("points")

            result = crop_free_selection(
                image,
                points
            )

        else:

            raise ValueError("不支持的选区类型")

        # 生成裁剪图片文件名
        crop_name = uuid4().hex + ".png"

        crop_path = CROP_FOLDER / crop_name

        # 保存裁剪图片
        result.save(crop_path, format="PNG")

        # 向前端返回裁剪结果
        return jsonify({

            "success": True,

            "message": "图纸裁剪成功",

            "crop_name": crop_name,

            "crop_url": url_for(
                "crop_preview",
                filename=crop_name
            ),

            "width": result.width,

            "height": result.height
        })

    except ValueError as e:

        return jsonify({
            "success": False,
            "message": str(e)
        }), 400

    except Exception:

        app.logger.exception("图纸裁剪失败")

        return jsonify({
            "success": False,
            "message": "图纸裁剪失败"
        }), 500


# ========================================
# 裁剪图片访问路由
# ========================================

@app.route("/crop-preview/<filename>")
def crop_preview(filename):

    return send_from_directory(
        CROP_FOLDER,
        filename
    )

# ========================================
# 网页识别接口与结果访问（仅本机 Demo）
# ========================================
@app.route("/recognize", methods=["POST"])
def recognize():
    # web.create_app replaces this endpoint with the local pipeline.
    return jsonify(success=False, message="请启动 web.py 使用本地识别"), 400

@app.route('/replay-result', methods=['POST'])
def replay_result():
    return jsonify(success=False, message='旧版云端任务回放已移除，请重新识别图纸。'), 410
