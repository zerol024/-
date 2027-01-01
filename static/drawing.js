// ========================================
// 1. 获取网页元素
// ========================================

const canvas = document.getElementById("drawingCanvas");
const ctx = canvas.getContext("2d");

const minimap = document.getElementById("minimapCanvas");
const miniCtx = minimap.getContext("2d");

const workspace = document.getElementById("workspace");

const panButton = document.getElementById("panMode");
const rectButton = document.getElementById("rectMode");
const freeButton = document.getElementById("freeMode");

const zoomInButton = document.getElementById("zoomIn");
const zoomOutButton = document.getElementById("zoomOut");

const fitButton = document.getElementById("fitView");
const clearButton = document.getElementById("clearSelection");

const zoomInfo = document.getElementById("zoomInfo");
const modeInfo = document.getElementById("modeInfo");
const selectionInfo = document.getElementById("selectionInfo");
// 获取裁剪按钮及结果显示区域
const cropButton =
    document.getElementById("cropSelection");

const cropResult =
    document.getElementById("cropResult");

const cropInfo =
    document.getElementById("cropInfo");

const cropImage =
    document.getElementById("cropImage");

// ========================================
// 2. 定义图纸及操作状态
// ========================================

const image = new Image();

let imageReady = false;

// 图纸显示比例
let scale = 1;

// 适应窗口时的比例
let fitScale = 1;

// 图纸左上角在主画布中的位置
let offsetX = 0;
let offsetY = 0;

// 主画布显示宽高
let viewWidth = 0;
let viewHeight = 0;

// 屏幕像素比例
let pixelRatio = 1;

// 当前操作模式
let mode = "pan";

// 鼠标操作状态
let isDragging = false;
let activePointer = null;

let lastMouseX = 0;
let lastMouseY = 0;

// 矩形框选起点和终点
let startPoint = null;
let endPoint = null;

// 最终选区：使用原始图像像素坐标
let selection = null;
// 已完成的自由框选区域
let freeSelection = null;

// 正在绘制的自由框选路径
let freePoints = [];

// 缩略图相关参数
let miniScale = 1;
let miniOffsetX = 0;
let miniOffsetY = 0;
let miniWidth = 0;
let miniHeight = 0;


// ========================================
// 3. 初始化画布
// ========================================

function resizeCanvas() {

    // Fill the entire workspace; avoid the browser's default 300x150 canvas size.
    canvas.style.width = "100%";
    canvas.style.height = "100%";
    viewWidth = Math.max(1, Math.round(workspace.clientWidth));
    viewHeight = Math.max(1, Math.round(workspace.clientHeight));

    pixelRatio = window.devicePixelRatio || 1;

    canvas.width = Math.round(viewWidth * pixelRatio);
    canvas.height = Math.round(viewHeight * pixelRatio);

    miniWidth = minimap.clientWidth;
    miniHeight = minimap.clientHeight;

    minimap.width = Math.round(miniWidth * pixelRatio);
    minimap.height = Math.round(miniHeight * pixelRatio);
}


// ========================================
// 4. 图纸加载
// ========================================

image.onload = function () {

    imageReady = true;

    resizeCanvas();

    fitImage();

    setMode("pan");
};

image.onerror = function () {

    selectionInfo.textContent = "图纸加载失败";
};

image.src = canvas.dataset.imageUrl;


// ========================================
// 5. 适应窗口
// ========================================

function fitImage() {

    if (!imageReady) {
        return;
    }

    // 计算图纸完整显示时的缩放比例
    fitScale = Math.min(
        viewWidth / image.naturalWidth,
        viewHeight / image.naturalHeight
    );

    scale = fitScale;

    // 将图纸放在工作区中央
    offsetX =
        (viewWidth - image.naturalWidth * scale) / 2;

    offsetY =
        (viewHeight - image.naturalHeight * scale) / 2;

    draw();
}


// ========================================
// 6. 限制图纸移动范围
// ========================================

function clamp(value, min, max) {

    return Math.max(min, Math.min(max, value));
}

function limitOffset() {

    const imageWidth = image.naturalWidth * scale;
    const imageHeight = image.naturalHeight * scale;

    // 图纸比工作区窄时，水平居中
    if (imageWidth <= viewWidth) {

        offsetX = (viewWidth - imageWidth) / 2;

    } else {

        offsetX = clamp(
            offsetX,
            viewWidth - imageWidth,
            0
        );
    }

    // 图纸比工作区矮时，垂直居中
    if (imageHeight <= viewHeight) {

        offsetY = (viewHeight - imageHeight) / 2;

    } else {

        offsetY = clamp(
            offsetY,
            viewHeight - imageHeight,
            0
        );
    }
}


// ========================================
// 7. 绘制主图纸
// ========================================
// 绘制自由框选路径
function drawFreePath(
    targetCtx,
    points,
    drawScale,
    drawOffsetX,
    drawOffsetY,
    color,
    closed
) {

    if (!points || points.length < 2) {
        return;
    }

    // 开始绘制路径
    targetCtx.beginPath();

    // 移动到第一个坐标点
    targetCtx.moveTo(
        drawOffsetX + points[0].x * drawScale,
        drawOffsetY + points[0].y * drawScale
    );

    // 依次连接后续坐标点
    for (let i = 1; i < points.length; i++) {

        targetCtx.lineTo(
            drawOffsetX + points[i].x * drawScale,
            drawOffsetY + points[i].y * drawScale
        );
    }

    // 完成框选后闭合路径
    if (closed) {

        targetCtx.closePath();

        targetCtx.fillStyle = color === "#2563eb"
            ? "rgba(37, 99, 235, 0.15)"
            : "rgba(234, 88, 12, 0.15)";

        targetCtx.fill("evenodd");
    }

    // 绘制路径边框
    targetCtx.strokeStyle = color;
    targetCtx.lineWidth = 2;
    targetCtx.lineJoin = "round";
    targetCtx.lineCap = "round";

    targetCtx.stroke();
}

function draw() {

    if (!imageReady) {
        return;
    }

    // 设置屏幕像素比例
    ctx.setTransform(
        pixelRatio, 0, 0, pixelRatio, 0, 0
    );

    // 清除画布
    ctx.imageSmoothingEnabled = true;
    if ("imageSmoothingQuality" in ctx) ctx.imageSmoothingQuality = "high";
    ctx.clearRect(0, 0, viewWidth, viewHeight);

    // 绘制缩放后的图纸
    ctx.drawImage(
        image,
        offsetX,
        offsetY,
        image.naturalWidth * scale,
        image.naturalHeight * scale
    );

    // 绘制已有选区
    if (selection) {

        const x = offsetX + selection.x * scale;
        const y = offsetY + selection.y * scale;

        const width = selection.width * scale;
        const height = selection.height * scale;

        ctx.fillStyle = "rgba(0, 120, 255, 0.15)";
        ctx.strokeStyle = "#2563eb";
        ctx.lineWidth = 2;

        ctx.fillRect(x, y, width, height);
        ctx.strokeRect(x, y, width, height);
    }


    // 绘制已经完成的自由选区
    if (freeSelection) {
        drawFreePath(
        
            ctx,
            freeSelection,
            scale,
            offsetX,
            offsetY,
            "#2563eb",
             true
            );
        }

    // 绘制正在选择的自由路径
    if (isDragging && mode === "free") {
    
        drawFreePath(
            ctx,
            freePoints,
            scale,
            offsetX,
            offsetY,
            "#2563eb",
            false
        );
    }

    // 更新缩放比例
    zoomInfo.textContent =
        Math.round(scale / fitScale * 100) + "%";

    // 同时更新缩略图
    drawMinimap();
}


// ========================================
// 8. 绘制缩略导航图
// ========================================

function drawMinimap() {

    miniCtx.setTransform(
        pixelRatio, 0, 0, pixelRatio, 0, 0
    );

    miniCtx.clearRect(
        0, 0, miniWidth, miniHeight
    );

    // 计算完整图纸在缩略图中的比例
    miniScale = Math.min(
        miniWidth / image.naturalWidth,
        miniHeight / image.naturalHeight
    );

    const width = image.naturalWidth * miniScale;
    const height = image.naturalHeight * miniScale;

    // 缩略图居中
    miniOffsetX = (miniWidth - width) / 2;
    miniOffsetY = (miniHeight - height) / 2;

    // 绘制完整图纸
    miniCtx.drawImage(
        image,
        miniOffsetX,
        miniOffsetY,
        width,
        height
    );

    // 计算主工作区对应的原图范围
    const left = clamp(
        -offsetX / scale,
        0,
        image.naturalWidth
    );

    const top = clamp(
        -offsetY / scale,
        0,
        image.naturalHeight
    );

    const right = clamp(
        (viewWidth - offsetX) / scale,
        0,
        image.naturalWidth
    );

    const bottom = clamp(
        (viewHeight - offsetY) / scale,
        0,
        image.naturalHeight
    );

    // 将浏览范围转换成缩略图坐标
    const x = miniOffsetX + left * miniScale;
    const y = miniOffsetY + top * miniScale;

    const w = (right - left) * miniScale;
    const h = (bottom - top) * miniScale;

    // 蓝色矩形：当前浏览范围
    miniCtx.fillStyle = "rgba(37, 99, 235, 0.15)";
    miniCtx.strokeStyle = "#2563eb";
    miniCtx.lineWidth = 1.5;

    miniCtx.fillRect(x, y, w, h);
    miniCtx.strokeRect(x, y, w, h);

    // 橙色矩形：当前实际框选区域
    if (selection) {

        miniCtx.strokeStyle = "#ea580c";
        miniCtx.lineWidth = 1.5;

        miniCtx.strokeRect(
            miniOffsetX + selection.x * miniScale,
            miniOffsetY + selection.y * miniScale,
            selection.width * miniScale,
            selection.height * miniScale
        );
    }
    // 在缩略图中显示已完成的自由选区

    if (freeSelection) {
        drawFreePath(
            miniCtx,
            freeSelection,
            miniScale,
            miniOffsetX,
            miniOffsetY,
            "#ea580c",
            true
        );
    }
    // 在缩略图中显示正在绘制的自由路径

    if (isDragging && mode === "free") {
        drawFreePath(
            miniCtx,
            freePoints,
            miniScale,
            miniOffsetX,
            miniOffsetY,
            "#ea580c",
            false
        );  
    }
}


// ========================================
// 9. 图纸缩放
// ========================================

function zoomAt(factor, mouseX, mouseY) {

    if (!imageReady || isDragging) {
        return;
    }

    // 缩放前鼠标对应的原图坐标
    const imageX = (mouseX - offsetX) / scale;
    const imageY = (mouseY - offsetY) / scale;

    // 限制缩放范围
    const newScale = clamp(
        scale * factor,
        fitScale,
        fitScale * 16
    );

    scale = newScale;

    // 缩放后保持鼠标指向的图纸位置
    offsetX = mouseX - imageX * scale;
    offsetY = mouseY - imageY * scale;

    limitOffset();

    draw();
}

// 放大按钮
zoomInButton.addEventListener("click", function () {

    zoomAt(
        1.25,
        viewWidth / 2,
        viewHeight / 2
    );
});

// 缩小按钮
zoomOutButton.addEventListener("click", function () {

    zoomAt(
        1 / 1.25,
        viewWidth / 2,
        viewHeight / 2
    );
});

// 鼠标滚轮缩放
canvas.addEventListener("wheel", function (event) {

    event.preventDefault();

    const rect = canvas.getBoundingClientRect();

    const mouseX = event.clientX - rect.left;
    const mouseY = event.clientY - rect.top;

    const factor = event.deltaY < 0 ? 1.15 : 1 / 1.15;

    zoomAt(factor, mouseX, mouseY);

}, { passive: false });


// ========================================
// 10. 操作模式切换
// ========================================

function setMode(newMode) {

    if (isDragging) {
        return;
    }

    mode = newMode;

    panButton.classList.remove("active");
    rectButton.classList.remove("active");
    freeButton.classList.remove("active");

    if (mode === "pan") {

        panButton.classList.add("active");

        canvas.style.cursor = "grab";

        modeInfo.textContent = "当前模式：浏览模式";

    } else if (mode === "rect") {

        rectButton.classList.add("active");

        canvas.style.cursor = "crosshair";

        modeInfo.textContent = "当前模式：矩形框选";

    } else if (mode === "free") {

        freeButton.classList.add("active");

        canvas.style.cursor = "crosshair";

        modeInfo.textContent = "当前模式：自由框选";
    }
}

panButton.addEventListener("click", function () {

    setMode("pan");
});

rectButton.addEventListener("click", function () {

    setMode("rect");
});

freeButton.addEventListener("click", function () {

    setMode("free");
});

// ========================================
// 11. 鼠标坐标转换
// ========================================

function getMousePosition(event) {

    const rect = canvas.getBoundingClientRect();

    return {
        x: event.clientX - rect.left,
        y: event.clientY - rect.top
    };
}

function screenToImage(x, y) {

    return {

        x: clamp(
            (x - offsetX) / scale,
            0,
            image.naturalWidth
        ),

        y: clamp(
            (y - offsetY) / scale,
            0,
            image.naturalHeight
        )
    };
}


// ========================================
// 12. 主图纸鼠标操作
// ========================================

// 鼠标按下
canvas.addEventListener("pointerdown", function (event) {

    if (!imageReady || event.button !== 0 || isDragging) {
        return;
    }

    const mouse = getMousePosition(event);

    // 两种框选模式都必须从图纸内部开始
    if (mode === "rect" || mode === "free") {

        const rawX = (mouse.x - offsetX) / scale;
        const rawY = (mouse.y - offsetY) / scale;

        if (
            rawX < 0 ||
            rawY < 0 ||
            rawX > image.naturalWidth ||
            rawY > image.naturalHeight
        ) {
            return;
        }
    }

    isDragging = true;
    activePointer = event.pointerId;

    canvas.setPointerCapture(event.pointerId);

    lastMouseX = mouse.x;
    lastMouseY = mouse.y;

    // 浏览模式
    if (mode === "pan") {

        canvas.style.cursor = "grabbing";

    // 矩形框选模式
    } else if (mode === "rect") {

        startPoint = screenToImage(mouse.x, mouse.y);
        endPoint = startPoint;

        selection = null;
        freeSelection = null;
        freePoints = [];

        selectionInfo.textContent = "正在选择矩形区域……";

        draw();

    // 自由框选模式
    } else if (mode === "free") {

        selection = null;
        freeSelection = null;

        // 记录第一个坐标点
        freePoints = [
            screenToImage(mouse.x, mouse.y)
        ];

        selectionInfo.textContent = "正在绘制自由选区……";

        draw();
    }
});


// 鼠标移动
canvas.addEventListener("pointermove", function (event) {

    if (!isDragging || event.pointerId !== activePointer) {
        return;
    }

    const mouse = getMousePosition(event);

    // 浏览模式
    if (mode === "pan") {

        offsetX += mouse.x - lastMouseX;
        offsetY += mouse.y - lastMouseY;

        lastMouseX = mouse.x;
        lastMouseY = mouse.y;

        limitOffset();

    // 矩形框选
    } else if (mode === "rect") {

        endPoint = screenToImage(mouse.x, mouse.y);

        selection = {

            x: Math.min(startPoint.x, endPoint.x),

            y: Math.min(startPoint.y, endPoint.y),

            width: Math.abs(endPoint.x - startPoint.x),

            height: Math.abs(endPoint.y - startPoint.y)
        };

    // 自由框选
    } else if (mode === "free") {

        const point = screenToImage(mouse.x, mouse.y);

        const lastPoint =
            freePoints[freePoints.length - 1];

        // 计算与上一个点之间的距离
        const distance = Math.hypot(
            point.x - lastPoint.x,
            point.y - lastPoint.y
        );

        // 避免保存过多距离过近的点
        if (distance >= 2 / scale) {

            freePoints.push(point);
        }
    }

    draw();
});


// 鼠标松开
canvas.addEventListener("pointerup", function (event) {

    if (!isDragging || event.pointerId !== activePointer) {
        return;
    }

    isDragging = false;
    activePointer = null;

    // 浏览模式
    if (mode === "pan") {

        canvas.style.cursor = "grab";

    // 矩形框选模式
    } else if (mode === "rect") {

        const mouse = getMousePosition(event);

        endPoint = screenToImage(mouse.x, mouse.y);

        const x = Math.floor(
            Math.min(startPoint.x, endPoint.x)
        );

        const y = Math.floor(
            Math.min(startPoint.y, endPoint.y)
        );

        const right = Math.ceil(
            Math.max(startPoint.x, endPoint.x)
        );

        const bottom = Math.ceil(
            Math.max(startPoint.y, endPoint.y)
        );

        const width = right - x;
        const height = bottom - y;

        if (
            Math.abs(endPoint.x - startPoint.x) < 1 ||
            Math.abs(endPoint.y - startPoint.y) < 1
        ) {

            selection = null;

            selectionInfo.textContent = "当前未选择区域";

        } else {

            selection = {
                x: x,
                y: y,
                width: width,
                height: height
            };

            selectionInfo.textContent =
                "矩形选区：X = " + x +
                "，Y = " + y +
                "，宽度 = " + width +
                "，高度 = " + height;
        }

    // 自由框选模式
    } else if (mode === "free") {

        const mouse = getMousePosition(event);

        const finalPoint = screenToImage(
            mouse.x,
            mouse.y
        );

        freePoints.push(finalPoint);

        // 计算自由选区外接矩形
        let minX = Infinity;
        let minY = Infinity;

        let maxX = -Infinity;
        let maxY = -Infinity;

        for (const point of freePoints) {

            minX = Math.min(minX, point.x);
            minY = Math.min(minY, point.y);

            maxX = Math.max(maxX, point.x);
            maxY = Math.max(maxY, point.y);
        }

        // 判断路径是否存在有效面积
        let area = 0;

        for (let i = 0; i < freePoints.length; i++) {

            const a = freePoints[i];

            const b = freePoints[
                (i + 1) % freePoints.length
            ];

            area += a.x * b.y - b.x * a.y;
        }

        area = Math.abs(area) / 2;

        // 排除过小或无效的自由选区
        if (
            freePoints.length < 3 ||
            maxX - minX < 1 ||
            maxY - minY < 1 ||
            area < 1
        ) {

            freeSelection = null;

            selectionInfo.textContent = "当前未选择区域";

        } else {

            // 保存最终自由选区
            freeSelection = freePoints.map(function (point) {

                return {
                    x: point.x,
                    y: point.y
                };
            });

            selectionInfo.textContent =
                "自由选区：共 " +
                freeSelection.length +
                " 个路径点，外接范围 " +
                Math.ceil(maxX - minX) +
                " × " +
                Math.ceil(maxY - minY) +
                " px";
        }

        // 清空临时绘制路径
        freePoints = [];
    }

    draw();
});


// 鼠标操作意外中断
canvas.addEventListener("pointercancel", function (event) {

    if (event.pointerId !== activePointer) {
        return;
    }

    if (mode === "rect" && isDragging) {

        selection = null;

        selectionInfo.textContent = "当前未选择区域";

    } else if (mode === "free" && isDragging) {

        freePoints = [];
        freeSelection = null;

        selectionInfo.textContent = "当前未选择区域";
    }

    isDragging = false;
    activePointer = null;

    canvas.style.cursor =
        mode === "pan" ? "grab" : "crosshair";

    draw();
});


// ========================================
// 13. 缩略图点击和拖动导航
// ========================================

function navigateMinimap(event) {

    if (!imageReady || isDragging) {
        return;
    }

    const rect = minimap.getBoundingClientRect();

    const mouseX = event.clientX - rect.left;
    const mouseY = event.clientY - rect.top;

    // 缩略图坐标转换为原图坐标
    const imageX = clamp(
        (mouseX - miniOffsetX) / miniScale,
        0,
        image.naturalWidth
    );

    const imageY = clamp(
        (mouseY - miniOffsetY) / miniScale,
        0,
        image.naturalHeight
    );

    // 将目标位置移动到主工作区中央
    offsetX = viewWidth / 2 - imageX * scale;

    offsetY = viewHeight / 2 - imageY * scale;

    limitOffset();

    draw();
}

minimap.addEventListener("pointerdown", function (event) {

    if (event.button !== 0 || isDragging) {
        return;
    }

    minimap.setPointerCapture(event.pointerId);

    navigateMinimap(event);
});

minimap.addEventListener("pointermove", function (event) {

    if (minimap.hasPointerCapture(event.pointerId)) {

        navigateMinimap(event);
    }
});


// ========================================
// 14. 清除选区和适应窗口
// ========================================

clearButton.addEventListener("click", function () {

    if (isDragging) {
        return;
    }

    // 清除矩形选区
    selection = null;

    // 清除自由选区
    freeSelection = null;
    freePoints = [];

    selectionInfo.textContent = "当前未选择区域";

    draw();
});

fitButton.addEventListener("click", function () {

    if (!isDragging) {

        fitImage();
    }
});


// ========================================
// 15. 浏览器窗口尺寸变化
// ========================================

const observer = new ResizeObserver(function () {

    if (!imageReady) {
        return;
    }

    if (isDragging && mode === "rect") {

        selection = null;

        selectionInfo.textContent = "当前未选择区域";

    } else if (isDragging && mode === "free") {

        freeSelection = null;
        freePoints = [];

        selectionInfo.textContent = "当前未选择区域";
    }

    if (
        activePointer !== null &&
        canvas.hasPointerCapture(activePointer)
    ) {

        canvas.releasePointerCapture(activePointer);
    }

    isDragging = false;
    activePointer = null;

    resizeCanvas();

    fitImage();

    canvas.style.cursor =
        mode === "pan" ? "grab" : "crosshair";
});

observer.observe(workspace);

// ========================================
// 16. 将选区发送给后端进行图像裁剪
// ========================================

// 复用原始像素坐标，裁剪和识别共用同一个选区入口。
const recognizeButton = document.getElementById('recognizeSelection');
const modelSelect = document.getElementById('aiModel');
const aiResult = document.getElementById('aiResult');
const aiOutput = document.getElementById('aiOutput');
const aiStatus = document.getElementById('aiStatus');
const aiStats = document.getElementById('aiStats');
const aiWarnings = document.getElementById('aiWarnings');
const annotatedImage = document.getElementById('annotatedImage');
const showBbox = document.getElementById('showBbox');
const imageDownload = document.getElementById('imageDownload');
const jsonDownload = document.getElementById('jsonDownload');
const tableDownload = document.getElementById('tableDownload');
const tableBody = document.querySelector('#dimensionTable tbody');
let busy = false;
let currentRecognition = null;

function selectedData() {
    if (!imageReady) throw new Error('请先上传图纸');
    if (isDragging) throw new Error('请先完成区域框选');
    const preview_name = canvas.dataset.previewName;
    if (selection) return {preview_name, type: 'rect', selection: {...selection}};
    if (freeSelection) return {preview_name, type: 'free', points: freeSelection.map(p => ({...p}))};
    throw new Error('请先选择需要裁剪的区域');
}

async function postJSON(url, data) {
    const response = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)});
    let result;
    try { result = await response.json(); }
    catch (_) { throw new Error('服务器返回异常（HTTP ' + response.status + '），请检查 Flask 终端。'); }
    if (!response.ok || !result.success) throw new Error(result.message || '请求失败');
    return result;
}

function setBusy(value) {
    busy = value;
    cropButton.disabled = value;
    recognizeButton.disabled = value;
    modelSelect.disabled = value;
    document.getElementById('replayJob').disabled = value;
    document.getElementById('fixLocation').disabled = value;
    document.getElementById('numberStart').disabled = value;
    document.querySelector('form button[type="submit"]').disabled = value;
}

function resetRecognition() {
    currentRecognition = null;
    closeFix();
    aiResult.hidden = true;
    aiOutput.hidden = true;
    annotatedImage.hidden = true;
    annotatedImage.removeAttribute('src');
    tableBody.replaceChildren();
    aiWarnings.replaceChildren();
    aiWarnings.hidden = true;
    showBbox.checked = false;
}

function showCrop(result, type) {
    cropResult.hidden = false;
    cropInfo.textContent = '裁剪成功，选区类型：' + (type === 'rect' ? '矩形选区' : '自由选区') + '，图像尺寸：' + result.width + ' × ' + result.height + ' px';
    cropImage.onload = () => { cropImage.hidden = false; };
    cropImage.onerror = () => { cropImage.hidden = true; cropInfo.textContent += '（预览加载失败）'; };
    cropImage.src = result.crop_url;
}

function updateAnnotatedImage() {
    if (!currentRecognition || !currentRecognition.visual_ok) return;
    annotatedImage.hidden = false;
    annotatedImage.src = showBbox.checked ? currentRecognition.bbox_url : currentRecognition.bubble_url;
    annotatedImage.alt = showBbox.checked ? '定位检查图' : '自动编号图纸';
    imageDownload.href = annotatedImage.src;
}
showBbox.addEventListener('change', updateAnnotatedImage);

function renderRecognition(result) {
    currentRecognition = result;
    document.getElementById('historyJob').value = result.job_id;
    const fixSelect = document.getElementById('fixItem');
    fixSelect.replaceChildren();
    for (const item of result.items) { const option = document.createElement('option'); option.value = item.id; option.textContent = (item.display_number || '待确认') + '：' + (item.raw_text || item.value); fixSelect.appendChild(option); }
    const fields = ['display_number', 'type', 'value', 'upper_tolerance', 'lower_tolerance', 'quantity', 'description'];
    tableBody.replaceChildren();
    for (const item of result.items) {
        const row = document.createElement('tr');
        if (item.needs_review === true) row.classList.add('review-row');
        for (const key of fields) {
            const cell = document.createElement('td');
            const value = key === 'display_number' ? (item.display_number ?? item.id) : item[key];
            if (key === 'display_number') cell.title = item.number_source === 'original' ? '原图编号（模型关联，需核对）' : item.number_source === 'uncertain' ? '待确认编号，未绘制气泡' : '新增编号';
            cell.textContent = value === null || value === undefined || value === '' ? '—' : String(value);
            if (key === 'description' && item.needs_review === true) {
                cell.textContent += ' 【待复核】';
                cell.title = item.review_reason || '请核对原图';
            }
            row.appendChild(cell);
        }
        tableBody.appendChild(row);
    }
    const info = result.info;
    aiStats.textContent = '模型：' + info.model + ' ｜ 指标：' + result.items.length + ' 项 ｜ 有效定位框：' + result.valid_bbox + ' ｜ 原图编号：' + (result.inherited_count ?? 0) + ' ｜ 新增气泡：' + (result.drawn ?? '未知') + '/' + (result.generated_count ?? '未知') + ' ｜ 待确认编号：' + (result.pending_count ?? 0) + (result.replayed_from ? ' ｜ 原识别API耗时：' : ' ｜ API耗时：') + info.elapsed_seconds + ' s ｜ Token：' + (info.total_tokens ?? '未返回') + ' ｜ 待复核：' + result.review_count;
    jsonDownload.href = result.json_url;
    tableDownload.href = result.table_url;
    showBbox.disabled = !result.visual_ok;
    imageDownload.hidden = !result.visual_ok;
    annotatedImage.hidden = !result.visual_ok;
    showBbox.checked = false;
    if (result.visual_ok) updateAnnotatedImage();
    aiWarnings.replaceChildren();
    for (const warning of result.warnings || []) {
        const p = document.createElement('p'); p.textContent = warning; aiWarnings.appendChild(p);
    }
    aiWarnings.hidden = !(result.warnings || []).length;
    aiStatus.textContent = result.visual_ok ? (result.replayed_from ? '本地重绘完成，未调用模型，请人工复核。' : '识别完成，请人工复核。') : '识别完成，编号图未成功生成，请查看提示。';
    aiOutput.hidden = false;
    aiResult.scrollIntoView({behavior: 'smooth', block: 'start'});
}

async function verifyRecognitionService() {
    const response = await fetch('/service-version', {cache: 'no-store'});
    if (!response.ok) throw new Error('后端仍是旧版或未启动，请停止旧服务器并运行新版 app.py。本次未调用模型。');
    const result = await response.json();
    if (result.service_version !== 'Demo V1.3.2') throw new Error('前后端版本不一致，本次未调用模型。');
}

async function runSelection(recognize) {
    if (busy) return;
    if (recognize) {
        try { await verifyRecognitionService(); } catch (error) { alert(error.message); return; }
        if (busy) return;
    }
    let data;
    try { data = selectedData(); } catch (error) { alert(error.message); return; }
    const model = modelSelect.value;
    setBusy(true);
    resetRecognition();
    cropResult.hidden = false;
    cropImage.hidden = true;
    cropInfo.textContent = '正在裁剪图纸……';
    let stage = 'crop';
    try {
        const crop = await postJSON('/crop', data);
        showCrop(crop, data.type);
        if (!recognize) return;
        stage = 'recognize';
        aiResult.hidden = false;
        aiStatus.textContent = '正在调用 ' + model + ' 识别本次选区并绘制编号，请勿关闭页面或重复提交……';
        aiResult.scrollIntoView({behavior: 'smooth', block: 'start'});
        const result = await postJSON('/recognize', {crop_name: crop.crop_name, model, start_number: getNumberStart()});
        renderRecognition(result);
    } catch (error) {
        if (stage === 'crop') cropInfo.textContent = '裁剪失败：' + error.message;
        else { aiResult.hidden = false; aiStatus.textContent = '识别失败：' + error.message; }
    } finally { setBusy(false); }
}

cropButton.addEventListener('click', () => runSelection(false));
recognizeButton.addEventListener('click', () => runSelection(true));


function getNumberStart() {
    const field = document.getElementById('numberStart');
    if (!field.value) return null;
    const n = Number(field.value);
    if (!Number.isInteger(n) || n < 1 || n > 99999999) throw new Error('新增编号起点必须为正整数（最多8位）。');
    return n;
}
const fixImage = document.getElementById('fixImage');
const fixHint = document.getElementById('fixHint');
const cancelFix = document.getElementById('cancelFix');
let firstCorner = null;
let fixingId = null;
function closeFix() {
    firstCorner = null; fixingId = null;
    fixImage.hidden = true; fixImage.style.display = 'none';
    fixHint.hidden = true; cancelFix.hidden = true;
}
async function replayLocal(payload) {
    if (busy) return;
    try {
        await verifyRecognitionService();
        if (busy) return;
        setBusy(true);
        const result = await postJSON('/replay-result', payload);
        closeFix();
        aiResult.hidden = false;
        renderRecognition(result);
    } catch (error) { alert(error.message); }
    finally { setBusy(false); }
}
document.getElementById('replayJob').addEventListener('click', () => {
    if (busy) return;
    try { replayLocal({job_id: document.getElementById('historyJob').value.trim(), start_number:getNumberStart()}); }
    catch (error) { alert(error.message); }
});
document.getElementById('fixLocation').addEventListener('click', () => {
    if (busy || !currentRecognition || !currentRecognition.items.length) return;
    fixingId = Number(document.getElementById('fixItem').value);
    firstCorner = null;
    fixHint.textContent = '请依次点击目标尺寸文字的左上角和右下角（包含公差）。';
    fixHint.hidden = false; cancelFix.hidden = false;
    fixImage.src = currentRecognition.crop_url;
    fixImage.hidden = false; fixImage.style.display = 'block';
    fixImage.scrollIntoView({block:'center',behavior:'smooth'});
});
cancelFix.addEventListener('click', closeFix);
fixImage.addEventListener('click', event => {
    if (busy || fixingId === null || !fixImage.complete || !fixImage.naturalWidth) return;
    const r = fixImage.getBoundingClientRect();
    const point = [Math.max(0,Math.min(1000,Math.round((event.clientX-r.left)/r.width*1000))), Math.max(0,Math.min(1000,Math.round((event.clientY-r.top)/r.height*1000)))];
    if (!firstCorner) { firstCorner = point; fixHint.textContent = '已选择第一个角，请点击另一个角。'; return; }
    const b = [Math.min(firstCorner[0],point[0]),Math.min(firstCorner[1],point[1]),Math.max(firstCorner[0],point[0]),Math.max(firstCorner[1],point[1])];
    firstCorner = null;
    if (b[2]-b[0]<2 || b[3]-b[1]<2) { fixHint.textContent='范围太小，请重新点击两个角。'; return; }
    try { replayLocal({job_id: currentRecognition.job_id,item_id:fixingId,bbox:b,start_number:getNumberStart()}); }
    catch(error) { alert(error.message); }
});
