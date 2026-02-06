from ultralytics import YOLO
import cv2
import numpy as np
import json
import os
import time

# 读取配置文件
config_path = 'config.json'
if not os.path.exists(config_path):
    print(f"警告: 配置文件 {config_path} 不存在，使用默认配置")
    config = {}
else:
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    print(f"已加载配置文件: {config_path}")

# 从配置文件读取参数，如果不存在则使用默认值
model_path = config.get('model_path', 'best.pt')
input_size = config.get('input_size', 640)
video_path = config.get('video_path', 'test_detect.mp4')
conf_threshold = config.get('conf', 0.15)  # 降低置信度阈值以检测更多小目标
iou_threshold = config.get('iou', 0.45)
agnostic_nms = config.get('agnostic_nms', False)
max_det = config.get('max_det', 1000)
# 小目标检测优化参数
enable_image_enhancement = config.get('enable_image_enhancement', True)  # 启用图像增强
use_multi_scale = config.get('use_multi_scale', False)  # 多尺度检测（较慢但更准确）

# 可视化参数
box_thickness = config.get('box_thickness', 1)  # 检测框线宽（默认1，更细）
font_scale = config.get('font_scale', 0.4)  # 字体大小（默认0.4，更小）
font_thickness = config.get('font_thickness', 1)  # 字体粗细（默认1）
label_padding = config.get('label_padding', 2)  # 标签内边距（默认2）
show_confidence = config.get('show_confidence', True)  # 是否显示置信度

# 性能优化参数
skip_frames = config.get('skip_frames', 0)  # 跳帧数（0=处理每一帧，1=每2帧处理1帧，2=每3帧处理1帧）
auto_skip_frames = config.get('auto_skip_frames', True)  # 自动调整跳帧数以匹配视频FPS
play_at_original_fps = config.get('play_at_original_fps', True)  # 按原始FPS播放

# 加载模型
print(f"正在加载模型: {model_path}")
model = YOLO(model_path)

# 设置模型参数
model.overrides['conf'] = conf_threshold  # NMS confidence threshold
model.overrides['iou'] = iou_threshold  # NMS IoU threshold
model.overrides['agnostic_nms'] = agnostic_nms  # NMS class-agnostic
model.overrides['max_det'] = max_det  # maximum number of detections per image
model.overrides['imgsz'] = input_size  # 输入图像尺寸

print(f"模型配置: input_size={input_size}, conf={conf_threshold}, iou={iou_threshold}")
print(f"小目标优化: 图像增强={enable_image_enhancement}, 多尺度检测={use_multi_scale}")
print(f"可视化配置: 框线宽={box_thickness}, 字体大小={font_scale}")
print(f"性能配置: 跳帧数={skip_frames}, 自动跳帧={auto_skip_frames}, 原始FPS播放={play_at_original_fps}")

def draw_detections_custom(frame, result, model, box_thickness=1, font_scale=0.4, 
                           font_thickness=1, label_padding=2, show_confidence=True):
    """
    自定义绘制检测结果，使用更细的框和更小的标签
    """
    annotated_frame = frame.copy()
    
    if len(result.boxes) == 0:
        return annotated_frame
    
    # 获取图像尺寸
    h, w = frame.shape[:2]
    
    # 定义颜色（BGR格式）
    colors = [
        (0, 255, 0),    # 绿色
        (255, 0, 0),    # 蓝色
        (0, 0, 255),    # 红色
        (255, 255, 0),  # 青色
        (255, 0, 255),  # 洋红色
        (0, 255, 255),  # 黄色
    ]
    
    for i, box in enumerate(result.boxes):
        # 获取边界框坐标
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        
        # 确保坐标在图像范围内
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))
        
        # 获取类别和置信度
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = model.names[cls]
        
        # 选择颜色
        color = colors[cls % len(colors)]
        
        # 绘制检测框（使用更细的线条）
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, box_thickness)
        
        # ========== 标签绘制代码（已注释，如需显示标签可取消注释） ==========
        # # 准备标签文本
        # if show_confidence:
        #     label_text = f"{class_name} {conf:.2f}"
        # else:
        #     label_text = class_name
        # 
        # # 获取文本尺寸
        # font = cv2.FONT_HERSHEY_SIMPLEX
        # (text_width, text_height), baseline = cv2.getTextSize(
        #     label_text, font, font_scale, font_thickness
        # )
        # 
        # # 计算标签位置（放在框的上方，如果空间不够就放在框内）
        # label_y = y1 - text_height - baseline - label_padding
        # if label_y < 0:
        #     label_y = y1 + text_height + label_padding
        # 
        # # 绘制标签背景（半透明效果）
        # label_bg_x1 = x1
        # label_bg_y1 = label_y - text_height - label_padding
        # label_bg_x2 = x1 + text_width + label_padding * 2
        # label_bg_y2 = label_y + baseline + label_padding
        # 
        # # 确保标签背景在图像范围内
        # if label_bg_y1 < 0:
        #     label_bg_y1 = 0
        #     label_bg_y2 = text_height + label_padding * 2
        # if label_bg_x2 > w:
        #     label_bg_x1 = w - text_width - label_padding * 2
        #     label_bg_x2 = w
        # 
        # # 绘制半透明背景（通过叠加实现）
        # overlay = annotated_frame.copy()
        # cv2.rectangle(overlay, (label_bg_x1, label_bg_y1), 
        #               (label_bg_x2, label_bg_y2), color, -1)
        # cv2.addWeighted(overlay, 0.6, annotated_frame, 0.4, 0, annotated_frame)
        # 
        # # 绘制文本
        # cv2.putText(annotated_frame, label_text, 
        #            (x1 + label_padding, label_y), 
        #            font, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)
        # ====================================================================
    
    return annotated_frame

# 打开视频文件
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

print(f"视频信息: {width}x{height}, {fps} FPS, 总帧数: {total_frames}")

# 创建窗口
cv2.namedWindow('YOLOv8 Detection', cv2.WINDOW_NORMAL)

frame_count = 0

# 用于存储上一帧的结果（跳帧时使用）
last_annotated_frame = None
last_result = None

# 用于计算处理FPS和自动调整跳帧
processing_times = []
current_skip_frames = skip_frames
target_frame_time = 1.0 / fps if fps > 0 else 0.033  # 目标每帧时间（秒）

try:
    while True:
        # 读取一帧
        ret, frame = cap.read()
        
        if not ret:
            print("视频播放完毕")
            break
        
        frame_count += 1
        frame_start_time = time.time()
        
        # 跳帧处理：如果设置了跳帧，跳过某些帧的处理
        should_process = True
        if current_skip_frames > 0:
            if frame_count % (current_skip_frames + 1) != 0:
                should_process = False
                # 显示上一帧的结果以保持流畅
                if last_annotated_frame is not None:
                    display_frame = last_annotated_frame.copy()
                    # 添加跳帧提示
                    cv2.putText(display_frame, f"Frame: {frame_count} (Skipped)", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
                    cv2.imshow('YOLOv8 Detection', display_frame)
                else:
                    cv2.imshow('YOLOv8 Detection', frame)
                
                # 按原始FPS播放
                if play_at_original_fps:
                    delay_ms = int(1000 / fps) if fps > 0 else 33
                    key = cv2.waitKey(delay_ms) & 0xFF
                else:
                    key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("用户中断播放")
                    break
                continue
        
        # 处理当前帧
        if should_process:
            # 图像增强处理（有助于检测小目标）
            processed_frame = frame.copy()
            if enable_image_enhancement:
                # 使用CLAHE (Contrast Limited Adaptive Histogram Equalization) 增强对比度
                lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                l = clahe.apply(l)
                processed_frame = cv2.merge([l, a, b])
                processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_LAB2BGR)
            
            # 对当前帧进行检测
            detection_start = time.time()
            if use_multi_scale:
                # 多尺度检测：使用更大的输入尺寸来检测小目标
                # 使用1.5倍和2倍的输入尺寸进行检测，选择检测数量最多的结果
                scales = [input_size, int(input_size * 1.5), int(input_size * 2.0)]
                best_results = None
                max_detections = 0
                
                for scale in scales:
                    scale_results = model.predict(processed_frame, imgsz=scale, verbose=False, conf=conf_threshold)
                    if len(scale_results) > 0:
                        num_detections = len(scale_results[0].boxes)
                        if num_detections > max_detections:
                            max_detections = num_detections
                            best_results = scale_results
                
                results = best_results if best_results is not None else model.predict(processed_frame, verbose=False, conf=conf_threshold)
            else:
                results = model.predict(processed_frame, verbose=False, conf=conf_threshold)
            
            detection_time = time.time() - detection_start
            processing_times.append(detection_time)
            
            # 只保留最近10次的处理时间用于计算平均FPS
            if len(processing_times) > 10:
                processing_times.pop(0)
            
            # 获取检测结果
            result = results[0]
            last_result = result
            
            # 使用自定义绘制函数绘制检测结果（更细的框和更小的标签）
            annotated_frame = draw_detections_custom(
                processed_frame, result, model,
                box_thickness=box_thickness,
                font_scale=font_scale,
                font_thickness=font_thickness,
                label_padding=label_padding,
                show_confidence=show_confidence
            )
            last_annotated_frame = annotated_frame
            
            # 在帧上显示FPS信息
            avg_processing_time = sum(processing_times) / len(processing_times) if processing_times else 0
            processing_fps = 1.0 / avg_processing_time if avg_processing_time > 0 else 0
            
            # 显示信息
            info_y = 20
            cv2.putText(annotated_frame, f"Frame: {frame_count}", (10, info_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            info_y += 20
            cv2.putText(annotated_frame, f"Processing FPS: {processing_fps:.1f}", (10, info_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            info_y += 20
            cv2.putText(annotated_frame, f"Video FPS: {fps}", (10, info_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            info_y += 20
            if current_skip_frames > 0:
                cv2.putText(annotated_frame, f"Skip: {current_skip_frames} frames", (10, info_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            # 显示检测信息
            if len(result.boxes) > 0:
                print(f"帧 {frame_count}: 检测到 {len(result.boxes)} 个目标, 处理时间: {detection_time:.3f}s, 处理FPS: {processing_fps:.1f}")
            
            # 自动调整跳帧数以匹配视频FPS
            if auto_skip_frames and len(processing_times) >= 5:
                avg_time = sum(processing_times) / len(processing_times)
                if avg_time > target_frame_time * 1.2:  # 如果处理时间超过目标时间的1.2倍
                    # 增加跳帧数
                    if current_skip_frames < 5:  # 最多跳5帧
                        current_skip_frames += 1
                        print(f"处理速度较慢，自动增加跳帧数至 {current_skip_frames}")
                elif avg_time < target_frame_time * 0.8 and current_skip_frames > skip_frames:
                    # 减少跳帧数（但不能低于手动设置的最小值）
                    current_skip_frames = max(skip_frames, current_skip_frames - 1)
                    print(f"处理速度足够，自动减少跳帧数至 {current_skip_frames}")
        
        # 显示帧
        cv2.imshow('YOLOv8 Detection', annotated_frame)
        
        # 按原始FPS播放
        if play_at_original_fps:
            # 计算应该等待的时间
            elapsed_time = time.time() - frame_start_time
            delay_ms = max(1, int((target_frame_time - elapsed_time) * 1000))
            key = cv2.waitKey(delay_ms) & 0xFF
        else:
            key = cv2.waitKey(1) & 0xFF
        
        # 按 'q' 键退出
        if key == ord('q'):
            print("用户中断播放")
            break

except KeyboardInterrupt:
    print("\n检测被用户中断")

finally:
    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    print(f"总共处理了 {frame_count} 帧")
