import torch
from PIL import Image
import cv2
import numpy as np
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
import os

# 模型配置 - 完全本地加载模式
MODEL_DIR = "."  # 当前目录，包含 config.json, model.safetensors, preprocessor_config.json
VIDEO_PATH = "../yolov8/test_detect.mp4"  # 视频文件路径
CONFIDENCE_THRESHOLD = 0.5  # 置信度阈值

# 性能优化配置（CPU模式下的推荐设置）
MAX_INPUT_SIZE = 480  # 最大输入尺寸（降低分辨率可以大幅提升速度，CPU建议480或更小）
SKIP_FRAMES = 2  # 跳帧数（2=每3帧处理1帧，CPU建议2-3，GPU可以设为0-1）
ENABLE_TORCH_COMPILE = False  # 是否启用torch.compile（需要PyTorch 2.0+）

# 检查必要的文件是否存在
required_files = ["config.json", "model.safetensors", "preprocessor_config.json"]
missing_files = [f for f in required_files if not os.path.exists(os.path.join(MODEL_DIR, f))]

if missing_files:
    print(f"错误: 缺少必要的文件: {missing_files}")
    print("请确保以下文件存在于当前目录:")
    print("  - config.json")
    print("  - model.safetensors")
    print("  - preprocessor_config.json")
    exit(1)

# 从本地目录加载处理器
print("正在从本地加载图像处理器...")
processor = RTDetrImageProcessor.from_pretrained(MODEL_DIR, local_files_only=True)

# 从本地目录加载模型（包括权重）
print("正在从本地加载模型...")
model = RTDetrForObjectDetection.from_pretrained(MODEL_DIR, local_files_only=True)
print("成功加载本地模型")

# 设置为评估模式
model.eval()

# 如果有 GPU，将模型移到 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print(f"使用设备: {device}")

# 性能优化：预热模型（第一次推理通常较慢）
print("正在预热模型...")
dummy_image = Image.new('RGB', (640, 640), color='black')
dummy_inputs = processor(images=dummy_image, return_tensors="pt")
dummy_inputs = {k: v.to(device) for k, v in dummy_inputs.items()}
with torch.inference_mode():
    _ = model(**dummy_inputs)
print("模型预热完成")

# 可选：使用torch.compile优化（PyTorch 2.0+）
if ENABLE_TORCH_COMPILE and hasattr(torch, 'compile'):
    print("正在编译模型以优化性能...")
    model = torch.compile(model, mode='reduce-overhead')
    print("模型编译完成")

# 打开视频文件
video_path = VIDEO_PATH
if not os.path.exists(video_path):
    # 尝试其他可能的路径
    possible_paths = [
        "test_detect.mp4",
        "../yolov8/test_detect.mp4",
        "yolov8/test_detect.mp4"
    ]
    video_path = None
    for path in possible_paths:
        if os.path.exists(path):
            video_path = path
            break
    
    if video_path is None:
        print(f"错误: 找不到视频文件，请检查路径")
        exit()

cap = cv2.VideoCapture(video_path)

# 检查视频是否成功打开
if not cap.isOpened():
    print(f"错误: 无法打开视频文件 {video_path}")
    exit()

# 获取视频属性
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"\n视频信息: {width}x{height}, {fps} FPS, 总帧数: {total_frames}")
print("按 'q' 键退出播放\n")

# 创建窗口
cv2.namedWindow('RT-DETRv2 Detection', cv2.WINDOW_NORMAL)

frame_count = 0

def draw_detections(frame, results, model_config):
    """在帧上绘制检测结果"""
    annotated_frame = frame.copy()
    
    if len(results["scores"]) == 0:
        return annotated_frame
    
    h, w = frame.shape[:2]
    
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        if score < CONFIDENCE_THRESHOLD:
            continue
            
        # 获取类别名称
        class_name = model_config.id2label[label.item()]
        confidence = score.item()
        
        # RT-DETR 返回的坐标格式是归一化的 (x1, y1, x2, y2)
        # 需要转换为像素坐标
        box_tensor = box if isinstance(box, torch.Tensor) else torch.tensor(box)
        x1_norm, y1_norm, x2_norm, y2_norm = box_tensor.tolist()
        
        # 转换为像素坐标
        x1 = int(x1_norm * w)
        y1 = int(y1_norm * h)
        x2 = int(x2_norm * w)
        y2 = int(y2_norm * h)
        
        # 确保坐标在图像范围内
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))
        
        # 确保 x2 > x1 和 y2 > y1
        if x2 <= x1 or y2 <= y1:
            continue
        
        # 绘制检测框
        color = (0, 255, 0)  # 绿色 (BGR格式)
        thickness = 2
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)
        
        # 绘制标签和置信度
        label_text = f"{class_name}: {confidence:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 2
        
        # 获取文本大小
        (text_width, text_height), baseline = cv2.getTextSize(
            label_text, font, font_scale, font_thickness
        )
        
        # 绘制文本背景
        cv2.rectangle(
            annotated_frame,
            (x1, y1 - text_height - baseline - 5),
            (x1 + text_width + 5, y1),
            color,
            -1
        )
        
        # 绘制文本
        cv2.putText(
            annotated_frame,
            label_text,
            (x1 + 2, y1 - baseline - 2),
            font,
            font_scale,
            (0, 0, 0),  # 黑色文本
            font_thickness
        )
    
    return annotated_frame

try:
    import time
    
    # 存储上一帧的检测结果（用于跳帧时显示）
    last_results = None
    last_annotated_frame = None
    
    print(f"\n性能设置: 最大输入尺寸={MAX_INPUT_SIZE}, 跳帧数={SKIP_FRAMES}")
    print("开始处理视频...")
    print("提示: CPU推理可能较慢，请耐心等待...\n")
    
    while True:
        # 读取一帧
        ret, frame = cap.read()
        
        if not ret:
            print("视频播放完毕")
            break
        
        frame_count += 1
        
        # 先显示原始帧，让用户知道视频在播放
        display_frame = frame.copy()
        cv2.putText(display_frame, "Processing...", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(display_frame, f"Frame: {frame_count}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow('RT-DETRv2 Detection', display_frame)
        cv2.waitKey(1)  # 更新显示
        
        # 跳帧处理（用于加速）
        if SKIP_FRAMES > 0 and frame_count % (SKIP_FRAMES + 1) != 0:
            # 跳过这一帧，显示上一帧的检测结果
            if last_annotated_frame is not None:
                cv2.imshow('RT-DETRv2 Detection', last_annotated_frame)
            else:
                cv2.imshow('RT-DETRv2 Detection', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("用户中断播放")
                break
            continue
        
        # 开始检测
        print(f"正在处理第 {frame_count} 帧...", end='', flush=True)
        start_time = time.time()
        
        # 降低输入分辨率以提升速度
        original_h, original_w = frame.shape[:2]
        scale = min(MAX_INPUT_SIZE / original_w, MAX_INPUT_SIZE / original_h)
        if scale < 1.0:
            new_w = int(original_w * scale)
            new_h = int(original_h * scale)
            frame_resized = cv2.resize(frame, (new_w, new_h))
            print(f" (缩放至 {new_w}x{new_h})", end='', flush=True)
        else:
            frame_resized = frame
            new_w, new_h = original_w, original_h
        
        # 将 BGR 转换为 RGB（OpenCV 使用 BGR，PIL 使用 RGB）
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        
        # 转换为 PIL Image
        pil_image = Image.fromarray(frame_rgb)
        
        # 预处理
        print(" [预处理中...]", end='', flush=True)
        inputs = processor(images=pil_image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # 推理（使用inference_mode比no_grad更快）
        print(" [推理中...]", end='', flush=True)
        with torch.inference_mode():
            outputs = model(**inputs)
        
        # 后处理 - 使用原始帧尺寸
        print(" [后处理中...]", end='', flush=True)
        target_sizes = torch.tensor([original_h, original_w]).to(device)  # [高度, 宽度]
        results = processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=CONFIDENCE_THRESHOLD
        )[0]
        
        inference_time = time.time() - start_time
        
        # 显示检测信息
        num_detections = len(results["scores"])
        print(f" [完成] 检测到 {num_detections} 个目标，耗时 {inference_time:.2f}s")
        
        if num_detections > 0:
            for i, (score, label, box) in enumerate(zip(
                results["scores"], results["labels"], results["boxes"]
            )):
                class_name = model.config.id2label[label.item()]
                print(f"  目标 {i+1}: {class_name} (置信度: {score:.3f})")
        
        # 在原始尺寸的帧上绘制检测结果
        annotated_frame = draw_detections(frame, results, model.config)
        
        # 保存当前结果供跳帧使用
        last_results = results
        last_annotated_frame = annotated_frame
        
        # 在帧上显示FPS信息
        fps_text = f"FPS: {1.0/inference_time:.1f}" if inference_time > 0 else "FPS: N/A"
        cv2.putText(annotated_frame, fps_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Frame: {frame_count}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Detections: {num_detections}", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # 显示帧
        cv2.imshow('RT-DETRv2 Detection', annotated_frame)
        
        # 按 'q' 键退出
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("用户中断播放")
            break

except KeyboardInterrupt:
    print("\n检测被用户中断")

finally:
    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n总共处理了 {frame_count} 帧")