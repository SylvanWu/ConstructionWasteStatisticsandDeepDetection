"""
可视化模块

提供绘制跟踪框、ROI、事件闪烁、库存显示等功能，并支持视频输出。
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from pathlib import Path
import time

from schemas import Track, BinEvent, EventType
from roi import ROIManager
from events import EventEngine


class Visualizer:
    """可视化器"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # 可视化参数
        self.draw_roi = config.get('draw_roi', True)
        self.draw_tracks = config.get('draw_tracks', True)
        self.draw_inventory = config.get('draw_inventory', True)
        self.draw_events = config.get('draw_events', True)
        self.font_scale = config.get('font_scale', 0.8)
        self.font_thickness = config.get('font_thickness', 2)
        self.track_history = config.get('track_history', 30)
        self.event_flash_frames = config.get('event_flash_frames', 10)
        
        # 颜色配置
        self.colors = self._generate_colors(20)
        self.roi_color = (0, 255, 0)  # 绿色
        self.event_flash_color = (0, 255, 255)  # 黄色
        self.text_color = (255, 255, 255)  # 白色
        self.background_color = (0, 0, 0)  # 黑色
        
        # 状态管理
        self.track_trails: Dict[int, List[Tuple[int, int]]] = {}
        self.event_flashes: List[Dict[str, Any]] = []
        self.frame_count = 0
        
        print("✅ 可视化器初始化完成")
    
    def _generate_colors(self, num_colors: int) -> List[Tuple[int, int, int]]:
        """生成区分度高的颜色"""
        colors = []
        for i in range(num_colors):
            hue = int(180 * i / num_colors)
            color = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
            colors.append((int(color[0]), int(color[1]), int(color[2])))
        return colors
    
    def draw_frame(self, image: np.ndarray, tracks: List[Track], 
                   roi_manager: ROIManager, event_engine: EventEngine,
                   new_events: List[BinEvent] = None) -> np.ndarray:
        """
        绘制完整的帧
        
        Args:
            image: 输入图像
            tracks: 跟踪结果
            roi_manager: ROI管理器
            event_engine: 事件引擎
            new_events: 新检测到的事件
            
        Returns:
            np.ndarray: 绘制后的图像
        """
        self.frame_count += 1
        result = image.copy()
        
        # 1. 绘制ROI
        if self.draw_roi and roi_manager.current_roi:
            result = roi_manager.draw_roi(result, self.roi_color, 3, 0.2)
        
        # 2. 绘制跟踪轨迹
        if self.draw_tracks:
            result = self._draw_track_trails(result, tracks)
        
        # 3. 绘制掩码与跟踪框和标签
        if self.draw_tracks:
            result = self._draw_masks(result, tracks)
            result = self._draw_tracks(result, tracks)
        
        # 4. 处理新事件
        if new_events:
            for event in new_events:
                self._add_event_flash(event)
        
        # 5. 绘制事件闪烁
        if self.draw_events:
            result = self._draw_event_flashes(result)
        
        # 6. 绘制库存和统计信息
        if self.draw_inventory:
            result = self._draw_inventory_and_stats(result, event_engine)
        
        # 7. 绘制帧信息
        result = self._draw_frame_info(result)
        
        return result
    
    def _draw_tracks(self, image: np.ndarray, tracks: List[Track]) -> np.ndarray:
        """绘制跟踪框和标签"""
        for track in tracks:
            # 选择颜色
            color = self.colors[track.track_id % len(self.colors)]
            
            # 绘制边界框
            bbox = track.bbox.to_xyxy()
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            # 绘制中心点
            center = track.center
            cv2.circle(image, (int(center[0]), int(center[1])), 4, color, -1)
            
            # 准备标签文本
            label = f"ID:{track.track_id} {track.class_name} {track.confidence:.2f}"
            
            # 计算文本尺寸
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, self.font_thickness
            )
            
            # 绘制文本背景
            cv2.rectangle(image, 
                         (x1, y1 - text_height - baseline - 5),
                         (x1 + text_width, y1),
                         color, -1)
            
            # 绘制文本
            cv2.putText(image, label,
                       (x1, y1 - baseline - 2),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       self.font_scale,
                       self.text_color,
                       self.font_thickness)
        
        return image

    def _draw_masks(self, image: np.ndarray, tracks: List[Track]) -> np.ndarray:
        """绘制分割掩码多边形（若有）"""
        overlay = image.copy()
        drawn = False
        for track in tracks:
            if getattr(track, 'mask', None) and len(track.mask) >= 3:
                color = self.colors[track.track_id % len(self.colors)]
                pts = np.array([[int(x), int(y)] for x, y in track.mask], dtype=np.int32)
                cv2.fillPoly(overlay, [pts], color)
                drawn = True
        if drawn:
            image = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)
        return image
    
    def _draw_track_trails(self, image: np.ndarray, tracks: List[Track]) -> np.ndarray:
        """绘制跟踪轨迹"""
        # 更新轨迹历史
        for track in tracks:
            if track.track_id not in self.track_trails:
                self.track_trails[track.track_id] = []
            
            center = (int(track.center[0]), int(track.center[1]))
            self.track_trails[track.track_id].append(center)
            
            # 限制轨迹长度
            if len(self.track_trails[track.track_id]) > self.track_history:
                self.track_trails[track.track_id].pop(0)
        
        # 绘制轨迹
        for track_id, trail in self.track_trails.items():
            if len(trail) > 1:
                color = self.colors[track_id % len(self.colors)]
                
                # 绘制轨迹线
                for i in range(1, len(trail)):
                    # 渐变透明度
                    alpha = i / len(trail)
                    thickness = max(1, int(3 * alpha))
                    
                    cv2.line(image, trail[i-1], trail[i], color, thickness)
        
        # 清理不活跃的轨迹
        active_track_ids = {track.track_id for track in tracks}
        inactive_ids = []
        for track_id in self.track_trails:
            if track_id not in active_track_ids:
                inactive_ids.append(track_id)
        
        for track_id in inactive_ids:
            del self.track_trails[track_id]
        
        return image
    
    def _add_event_flash(self, event: BinEvent):
        """添加事件闪烁效果"""
        flash = {
            'event': event,
            'start_frame': self.frame_count,
            'end_frame': self.frame_count + self.event_flash_frames,
            'color': self.event_flash_color if event.event_type == EventType.ENTER else (255, 0, 0)
        }
        self.event_flashes.append(flash)
    
    def _draw_event_flashes(self, image: np.ndarray) -> np.ndarray:
        """绘制事件闪烁效果"""
        # 移除过期的闪烁
        self.event_flashes = [f for f in self.event_flashes if f['end_frame'] > self.frame_count]
        
        # 绘制活跃的闪烁
        for flash in self.event_flashes:
            event = flash['event']
            color = flash['color']
            
            # 计算闪烁强度（随时间衰减）
            progress = (self.frame_count - flash['start_frame']) / self.event_flash_frames
            alpha = 1.0 - progress
            
            # 绘制闪烁圆圈
            if event.cross_point:
                center = (int(event.cross_point[0]), int(event.cross_point[1]))
                radius = int(50 * (1 + progress))  # 扩大的圆圈
                
                # 创建半透明覆盖层
                overlay = image.copy()
                cv2.circle(overlay, center, radius, color, 3)
                cv2.addWeighted(image, 1 - alpha * 0.7, overlay, alpha * 0.7, 0, image)
                
                # 绘制事件文本
                event_text = f"{event.event_type.value.upper()}!"
                cv2.putText(image, event_text,
                           (center[0] - 30, center[1] - radius - 10),
                           cv2.FONT_HERSHEY_SIMPLEX,
                           1.0, color, 3)
        
        return image
    
    def _draw_inventory_and_stats(self, image: np.ndarray, event_engine: EventEngine) -> np.ndarray:
        """绘制库存和统计信息"""
        stats = event_engine.get_statistics()
        
        # 库存信息
        inventory_text = f"Inventory: {stats['current_inventory']}"
        
        # 事件统计
        total_events = stats['total_events']
        events_text = f"Total Events: {total_events}"
        
        # 活跃跟踪
        active_tracks = stats['active_tracks']
        tracks_text = f"Active Tracks: {active_tracks}"
        
        # 帧计数
        frame_text = f"Frame: {stats['frame_count']}"
        
        # 准备绘制参数
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        thickness = 2
        margin = 20
        line_height = 40
        
        # 绘制背景
        bg_height = line_height * 5 + margin
        bg_width = 300
        overlay = image.copy()
        cv2.rectangle(overlay, (10, 10), (bg_width, bg_height), self.background_color, -1)
        cv2.addWeighted(image, 0.7, overlay, 0.3, 0, image)
        
        # 绘制文本
        texts = [inventory_text, events_text, tracks_text, frame_text]
        colors = [(0, 255, 0), (255, 255, 0), (0, 255, 255), (255, 255, 255)]
        
        for i, (text, color) in enumerate(zip(texts, colors)):
            y_pos = margin + (i + 1) * line_height
            cv2.putText(image, text, (margin, y_pos),
                       font, font_scale, color, thickness)
        
        return image
    
    def _draw_frame_info(self, image: np.ndarray) -> np.ndarray:
        """绘制帧信息"""
        # 时间戳
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        
        # 在右上角绘制时间戳
        text_size = cv2.getTextSize(timestamp, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        x_pos = image.shape[1] - text_size[0] - 20
        y_pos = 30
        
        # 绘制背景
        cv2.rectangle(image, 
                     (x_pos - 10, y_pos - 25),
                     (x_pos + text_size[0] + 10, y_pos + 5),
                     self.background_color, -1)
        
        # 绘制文本
        cv2.putText(image, timestamp, (x_pos, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.text_color, 2)
        
        return image


class VideoWriter:
    """视频写入器"""
    
    def __init__(self, output_path: str, fps: float = 30.0, codec: str = 'mp4v'):
        self.output_path = Path(output_path)
        self.fps = fps
        self.codec = codec
        self.writer = None
        self.frame_count = 0
        
        # 确保输出目录存在
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
    
    def write_frame(self, frame: np.ndarray):
        """写入一帧"""
        if self.writer is None:
            # 第一次写入时初始化writer
            height, width = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*self.codec)
            self.writer = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, (width, height))
            
            if not self.writer.isOpened():
                raise RuntimeError(f"无法创建视频写入器: {self.output_path}")
            
            print(f"✅ 视频写入器已创建: {self.output_path} ({width}x{height} @ {self.fps}fps)")
        
        self.writer.write(frame)
        self.frame_count += 1
    
    def release(self):
        """释放写入器"""
        if self.writer:
            self.writer.release()
            self.writer = None
            print(f"✅ 视频已保存: {self.output_path} ({self.frame_count} 帧)")


class SnippetSaver:
    """事件片段保存器"""
    
    def __init__(self, output_dir: str, snippet_frames: int = 60):
        self.output_dir = Path(output_dir)
        self.snippet_frames = snippet_frames
        self.frame_buffer = []
        self.event_counter = 0
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"✅ 片段保存器已初始化: {output_dir}")
    
    def add_frame(self, frame: np.ndarray):
        """添加帧到缓冲区"""
        self.frame_buffer.append(frame.copy())
        
        # 限制缓冲区大小
        if len(self.frame_buffer) > self.snippet_frames:
            self.frame_buffer.pop(0)
    
    def save_event_snippet(self, event: BinEvent):
        """保存事件片段"""
        if len(self.frame_buffer) < 10:  # 至少需要10帧
            return
        
        self.event_counter += 1
        snippet_dir = self.output_dir / f"E{self.event_counter:04d}"
        snippet_dir.mkdir(exist_ok=True)
        
        # 保存帧
        for i, frame in enumerate(self.frame_buffer):
            frame_path = snippet_dir / f"frame_{i:03d}.jpg"
            cv2.imwrite(str(frame_path), frame)
        
        # 保存事件信息
        event_info_path = snippet_dir / "event.json"
        with open(event_info_path, 'w', encoding='utf-8') as f:
            import json
            json.dump(event.to_dict(), f, indent=2, ensure_ascii=False)
        
        print(f"💾 事件片段已保存: {snippet_dir} ({len(self.frame_buffer)} 帧)")


def create_visualizer(config: Dict[str, Any]) -> Visualizer:
    """
    根据配置创建可视化器
    
    Args:
        config: 可视化配置
        
    Returns:
        Visualizer: 可视化器实例
    """
    return Visualizer(config)


if __name__ == "__main__":
    # 测试代码
    config = {
        'draw_roi': True,
        'draw_tracks': True,
        'draw_inventory': True,
        'draw_events': True,
        'font_scale': 0.8,
        'font_thickness': 2,
        'track_history': 30,
        'event_flash_frames': 10
    }
    
    visualizer = create_visualizer(config)
    print("可视化器测试完成")
