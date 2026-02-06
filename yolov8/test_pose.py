"""
无人机视角行人/车辆检测 - 使用 VisDrone 模型，风格与 test_version.py 一致
"""
from ultralyticsplus import YOLO, render_result

# 加载模型
model = YOLO('mshamrai/yolov8n-visdrone')

# 设置模型参数
model.overrides['conf'] = 0.25
model.overrides['iou'] = 0.45
model.overrides['agnostic_nms'] = False
model.overrides['max_det'] = 1000

# 测试源：图片/视频 URL 或本地路径（无人机视角效果最佳，本模型为航拍训练）
SOURCE = 'images/test.jpg'
# 无人机视角样本（推荐，检测框更多）：
# - VisDrone: https://github.com/VisDrone/VisDrone-Dataset → 从 README 里 Google Drive 下载 valset，解压后任选 .jpg，例如 SOURCE = 'VisDrone2019-DET-val/images/xxx.jpg'
# - Roboflow Universe 搜索 "aerial person" 或 "drone vehicle" 导出图片到项目目录，再设 SOURCE = 'xxx.jpg'
# 本地文件示例：SOURCE = 'bus.jpg'  或  SOURCE = 'drone_sample.jpg'

# 推理
results = model.predict(SOURCE)

# 查看结果
print(results[0].boxes)
render = render_result(model=model, image=SOURCE, result=results[0])
render.show()
