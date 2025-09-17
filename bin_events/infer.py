"""
主推理模块 - CLI入口

提供完整的入桶检测推理流程，支持视频、RTSP、摄像头和图像输入。
"""

import cv2
import yaml
import time
import click
import numpy as np
from pathlib import Path
from typing import List, Optional, Dict, Any, Union
from ultralytics import YOLO

from schemas import Detection, BBox, Config
from roi import ROIManager
from tracker import TrackerManager
from events import EventEngine, EventLogger
from viz import Visualizer, VideoWriter, SnippetSaver


class BinEventsInfer:
    """入桶事件检测推理器"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        初始化推理器
        
        Args:
            config_path: 配置文件路径
        """
        self.config = self._load_config(config_path)
        
        # 初始化组件
        self.detector = None
        self.roi_manager = ROIManager()
        self.tracker = TrackerManager(
            self.config.tracker.get('type', 'bytetrack'),
            **self.config.tracker
        )
        self.event_engine = None
        self.visualizer = Visualizer(self.config.viz)
        self.event_logger = None
        
        # 输出组件
        self.video_writer = None
        self.snippet_saver = None
        
        # 统计信息
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0.0
        
        print("✅ 入桶事件检测器初始化完成")
    
    def _load_config(self, config_path: str) -> Config:
        """加载配置文件"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config_data = yaml.safe_load(f)
            
            # 验证配置
            config = Config(**config_data)
            print(f"✅ 配置文件加载成功: {config_path}")
            return config
            
        except Exception as e:
            print(f"❌ 配置文件加载失败: {e}")
            # 返回默认配置
            return self._get_default_config()
    
    def _get_default_config(self) -> Config:
        """获取默认配置"""
        return Config(
            detector={
                'conf': 0.25,
                'imgsz': 832,
                'weights': 'yolo11n-seg.pt',
                'device': 'auto'
            },
            tracker={
                'type': 'bytetrack',
                'track_thresh': 0.6,
                'track_buffer': 30,
                'match_thresh': 0.8,
                'frame_rate': 30
            },
            events={
                'n_consist': 3,
                'm_window': 5,
                'cooldown_sec': 2.0,
                'inside_tau_in': 0.30,
                'inside_tau_out': 0.20,
                'min_track_length': 5,
                'direction_check': True
            },
            roi={
                'default_name': 'bin_roi',
                'stroke_width': 3,
                'stroke_color': [0, 255, 0],
                'fill_alpha': 0.2
            },
            viz={
                'draw_roi': True,
                'draw_tracks': True,
                'draw_inventory': True,
                'draw_events': True,
                'font_scale': 0.8,
                'font_thickness': 2,
                'track_history': 30,
                'event_flash_frames': 10
            },
            output={
                'fps_out': 30,
                'codec': 'mp4v',
                'save_events': True,
                'save_snippets': False,
                'snippet_frames': 60
            }
        )
    
    def load_model(self, weights_path: str) -> bool:
        """
        加载YOLO模型
        
        Args:
            weights_path: 模型权重路径
            
        Returns:
            bool: 加载是否成功
        """
        try:
            self.detector = YOLO(weights_path)
            print(f"✅ YOLO模型加载成功: {weights_path}")
            
            # 打印模型信息
            print(f"   设备: {self.detector.device}")
            print(f"   类别数: {len(self.detector.names)}")
            print(f"   类别: {list(self.detector.names.values())}")
            
            return True
            
        except Exception as e:
            print(f"❌ YOLO模型加载失败: {e}")
            return False
    
    def load_roi(self, roi_path: str) -> bool:
        """
        加载ROI
        
        Args:
            roi_path: ROI文件路径
            
        Returns:
            bool: 加载是否成功
        """
        success = self.roi_manager.load_roi(roi_path)
        if success:
            # 在此应用更宽松、更高召回的事件参数
            self.config.events['n_consist'] = 1
            self.config.events['m_window'] = 2
            self.config.events['cooldown_sec'] = 0.2
            self.config.events['inside_tau_in'] = 0.05
            self.config.events['inside_tau_out'] = 0.02
            self.config.events['min_track_length'] = 1
            self.config.events['direction_check'] = False
            # 初始化事件引擎
            self.event_engine = EventEngine(self.config.events, self.roi_manager)
        return success
    
    def detect_objects(self, image: np.ndarray) -> List[Detection]:
        """
        检测目标
        
        Args:
            image: 输入图像
            
        Returns:
            List[Detection]: 检测结果
        """
        if self.detector is None:
            return []
        
        try:
            # 执行推理
            results = self.detector(
                image,
                conf=self.config.detector.get('conf', 0.25),
                imgsz=self.config.detector.get('imgsz', 832),
                verbose=False
            )
            
            detections = []
            
            if results and len(results) > 0:
                result = results[0]

                # 读取分割掩码（若存在）
                masks_xy = None
                if hasattr(result, 'masks') and result.masks is not None:
                    try:
                        # ultralytics: masks.xy 为每个实例的多边形点列表
                        masks_xy = result.masks.xy
                    except Exception:
                        masks_xy = None

                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)

                    for i in range(len(boxes)):
                        x1, y1, x2, y2 = boxes[i]
                        confidence = float(confidences[i])
                        class_id = int(class_ids[i])

                        # 忽略bin类（class_id==0）
                        if class_id == 0:
                            continue

                        class_name = self.detector.names.get(class_id, f"class_{class_id}")

                        mask_poly = None
                        if masks_xy is not None and i < len(masks_xy) and masks_xy[i] is not None:
                            # 将多边形numpy数组转换为[[x,y], ...]
                            poly = masks_xy[i]
                            try:
                                mask_poly = [[float(p[0]), float(p[1])] for p in poly]
                            except Exception:
                                mask_poly = None

                        # 创建检测对象（带掩码）
                        detection = Detection(
                            class_id=class_id,
                            class_name=class_name,
                            confidence=confidence,
                            bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2),
                            mask=mask_poly
                        )
                        detections.append(detection)
            
            return detections
            
        except Exception as e:
            print(f"❌ 目标检测失败: {e}")
            return []
    
    def process_frame(self, image: np.ndarray, frame_id: int) -> np.ndarray:
        """
        处理单帧
        
        Args:
            image: 输入图像
            frame_id: 帧ID
            
        Returns:
            np.ndarray: 处理后的图像
        """
        # 1. 目标检测
        detections = self.detect_objects(image)
        
        # 2. 目标跟踪
        tracks = self.tracker.update(detections, frame_id)
        
        # 3. 事件检测
        new_events = []
        if self.event_engine:
            new_events = self.event_engine.update(tracks, frame_id)
            
            # 记录事件
            if self.event_logger:
                for event in new_events:
                    self.event_logger.log_event(event)
        
        # 4. 可视化
        result_image = self.visualizer.draw_frame(
            image, tracks, self.roi_manager, self.event_engine, new_events
        )
        
        # 5. 保存事件片段
        if self.snippet_saver:
            self.snippet_saver.add_frame(result_image)
            for event in new_events:
                self.snippet_saver.save_event_snippet(event)
        
        # 6. 更新FPS
        self._update_fps()
        
        return result_image
    
    def _update_fps(self):
        """更新FPS计算"""
        self.fps_counter += 1
        
        if self.fps_counter % 30 == 0:  # 每30帧计算一次
            current_time = time.time()
            elapsed = current_time - self.fps_start_time
            if elapsed > 0:
                self.current_fps = 30 / elapsed
            self.fps_start_time = current_time
    
    def run_on_video(self, source: str, output_path: Optional[str] = None,
                     events_path: Optional[str] = None, 
                     snippets_dir: Optional[str] = None,
                     show: bool = False) -> bool:
        """
        在视频上运行检测
        
        Args:
            source: 视频源（文件路径、摄像头ID或RTSP链接）
            output_path: 输出视频路径
            events_path: 事件日志路径
            snippets_dir: 事件片段保存目录
            show: 是否显示实时画面
            
        Returns:
            bool: 运行是否成功
        """
        # 初始化输出组件
        if output_path:
            self.video_writer = VideoWriter(
                output_path,
                fps=self.config.output.get('fps_out', 30),
                codec=self.config.output.get('codec', 'mp4v')
            )
        
        if events_path:
            self.event_logger = EventLogger(events_path)
        
        if snippets_dir and self.config.output.get('save_snippets', False):
            self.snippet_saver = SnippetSaver(
                snippets_dir,
                snippet_frames=self.config.output.get('snippet_frames', 60)
            )
        
        # 打开视频源
        cap = self._open_video_source(source)
        if cap is None:
            return False
        
        print(f"🎬 开始处理视频: {source}")
        if show:
            print("按 'q' 退出, 'e' 手动清空库存, 's' 截图")
        
        frame_id = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("视频处理完成或读取失败")
                    break
                
                # 处理帧
                result_frame = self.process_frame(frame, frame_id)
                
                # 写入输出视频
                if self.video_writer:
                    self.video_writer.write_frame(result_frame)
                
                # 显示实时画面
                if show:
                    cv2.imshow('Bin Events Detection', result_frame)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("用户退出")
                        break
                    elif key == ord('e') and self.event_engine:
                        # 手动清空库存
                        event = self.event_engine.manual_empty()
                        if self.event_logger:
                            self.event_logger.log_event(event)
                    elif key == ord('s'):
                        # 截图
                        screenshot_path = f"screenshot_{frame_id:06d}.jpg"
                        cv2.imwrite(screenshot_path, result_frame)
                        print(f"截图已保存: {screenshot_path}")
                
                frame_id += 1
                
                # 定期打印统计信息
                if frame_id % 100 == 0:
                    self._print_statistics(frame_id)
        
        except KeyboardInterrupt:
            print("\\n用户中断")
        
        except Exception as e:
            print(f"❌ 处理过程中出错: {e}")
            return False
        
        finally:
            # 清理资源
            cap.release()
            
            if self.video_writer:
                self.video_writer.release()
            
            if show:
                cv2.destroyAllWindows()
            
            # 保存最终事件日志
            if self.event_engine and events_path:
                self.event_engine.save_events(events_path.replace('.jsonl', '_final.jsonl'))
            
            # 打印最终统计
            self._print_final_statistics(frame_id)
        
        return True
    
    def _open_video_source(self, source: str) -> Optional[cv2.VideoCapture]:
        """打开视频源"""
        try:
            # 尝试转换为整数（摄像头ID）
            source_int = int(source)
            cap = cv2.VideoCapture(source_int)
            print(f"📹 打开摄像头: {source_int}")
        except ValueError:
            # 文件路径或RTSP链接
            cap = cv2.VideoCapture(source)
            if source.startswith(('http://', 'https://', 'rtsp://')):
                print(f"🌐 连接网络流: {source}")
            else:
                print(f"📁 打开视频文件: {source}")
        
        if not cap.isOpened():
            print(f"❌ 无法打开视频源: {source}")
            return None
        
        # 打印视频信息
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"   分辨率: {width}x{height}")
        print(f"   帧率: {fps:.2f}fps")
        if frame_count > 0:
            print(f"   总帧数: {frame_count}")
        
        return cap
    
    def _print_statistics(self, frame_id: int):
        """打印统计信息"""
        if self.event_engine:
            stats = self.event_engine.get_statistics()
            print(f"Frame {frame_id:6d} | FPS: {self.current_fps:5.1f} | "
                  f"Inventory: {stats['current_inventory']:3d} | "
                  f"Events: {stats['total_events']:3d} | "
                  f"Tracks: {stats['active_tracks']:2d}")
    
    def _print_final_statistics(self, total_frames: int):
        """打印最终统计信息"""
        print("\\n" + "="*60)
        print("最终统计信息")
        print("="*60)
        print(f"总处理帧数: {total_frames}")
        print(f"平均FPS: {self.current_fps:.2f}")
        
        if self.event_engine:
            stats = self.event_engine.get_statistics()
            print(f"最终库存: {stats['current_inventory']}")
            print(f"总事件数: {stats['total_events']}")
            print(f"事件类型分布: {stats['events_by_type']}")
            if stats['events_by_class']:
                print(f"类别事件分布: {stats['events_by_class']}")
        
        print("="*60)


# CLI接口
@click.command()
@click.option('--source', '-s', required=True, help='输入源 (视频文件/摄像头ID/RTSP链接)')
@click.option('--weights', '-w', help='YOLO模型权重路径')
@click.option('--roi', '-r', help='ROI配置文件路径')
@click.option('--config', '-c', default='config.yaml', help='配置文件路径')
@click.option('--out', '-o', help='输出视频路径')
@click.option('--events', '-e', help='事件日志输出路径')
@click.option('--snippets', help='事件片段保存目录')
@click.option('--show/--no-show', default=False, help='显示实时画面')
@click.option('--imgsz', type=int, help='输入图像尺寸')
@click.option('--conf', type=float, help='置信度阈值')
def main(source, weights, roi, config, out, events, snippets, show, imgsz, conf):
    """
    入桶事件检测系统
    
    示例:
    python -m bin_events.infer --source demo.mp4 --weights best.pt --roi roi.json --out output.mp4
    """
    print("🚀 启动入桶事件检测系统")
    
    # 创建推理器
    infer = BinEventsInfer(config)
    
    # 覆盖配置参数
    if imgsz:
        infer.config.detector['imgsz'] = imgsz
    if conf:
        infer.config.detector['conf'] = conf
    
    # 加载模型
    weights_path = weights or infer.config.detector.get('weights', 'yolo11n-seg.pt')
    if not infer.load_model(weights_path):
        print("模型加载失败，退出")
        return
    
    # 加载ROI
    if roi:
        if not infer.load_roi(roi):
            print("ROI加载失败，退出")
            return
    else:
        print("⚠️ 未指定ROI，事件检测将被禁用")
    
    # 运行检测
    success = infer.run_on_video(
        source=source,
        output_path=out,
        events_path=events,
        snippets_dir=snippets,
        show=show
    )
    
    if success:
        print("✅ 检测完成")
    else:
        print("❌ 检测失败")


if __name__ == "__main__":
    main()
