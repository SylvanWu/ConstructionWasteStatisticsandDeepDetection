"""
事件检测引擎

实现入桶事件的状态机逻辑，包括方向检查、时间一致性、冷却机制等。
"""

import time
import json
from typing import Dict, List, Optional, Any, Tuple, Set
from pathlib import Path
from collections import defaultdict, deque

from schemas import Track, BinEvent, EventType, TrackState, ROI
from roi import ROIManager


class EventEngine:
    """事件检测引擎"""
    
    def __init__(self, config: Dict[str, Any], roi_manager: ROIManager):
        self.config = config
        self.roi_manager = roi_manager
        
        # 事件参数
        # 更宽容的默认参数，可被配置覆盖
        self.n_consist = config.get('n_consist', 1)
        self.m_window = config.get('m_window', 2)
        self.cooldown_sec = config.get('cooldown_sec', 0.5)
        self.inside_tau_in = config.get('inside_tau_in', 0.12)
        self.inside_tau_out = config.get('inside_tau_out', 0.06)
        self.min_track_length = config.get('min_track_length', 2)
        self.direction_check = config.get('direction_check', False)
        
        # 状态管理
        self.track_states: Dict[int, TrackState] = {}
        self.track_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=self.m_window))
        self.events: List[BinEvent] = []
        self.inventory_count = 0
        
        # 统计
        self.total_events = 0
        self.frame_count = 0
        
        # 已记录入桶事件的轨迹ID集合（避免重复计数）
        self.recorded_into_bin_tracks: Set[int] = set()
        
        print(f"✅ 事件引擎初始化完成")
        print(f"   时间一致性: {self.n_consist}/{self.m_window}")
        print(f"   冷却时间: {self.cooldown_sec}s")
        print(f"   重叠阈值: {self.inside_tau_in}/{self.inside_tau_out}")
    
    def update(self, tracks: List[Track], frame_id: int) -> List[BinEvent]:
        """
        更新事件检测引擎
        
        Args:
            tracks: 当前帧的跟踪结果
            frame_id: 帧ID
            
        Returns:
            List[BinEvent]: 检测到的新事件
        """
        self.frame_count = frame_id
        new_events = []
        current_time = time.time()
        
        # 更新所有跟踪的状态
        active_track_ids = set()
        for track in tracks:
            active_track_ids.add(track.track_id)
            events = self._update_track_state(track, frame_id, current_time)
            new_events.extend(events)
        
        # 清理不活跃的跟踪
        self._cleanup_inactive_tracks(active_track_ids)
        
        # 更新统计与实时库存（基于已记录的入桶事件数量）
        self.total_events += len(new_events)
        self.inventory_count = len(self.recorded_into_bin_tracks)
        
        return new_events
    
    def _update_track_state(self, track: Track, frame_id: int, current_time: float) -> List[BinEvent]:
        """更新单个跟踪的状态"""
        track_id = track.track_id
        events = []
        
        # 获取或创建跟踪状态
        if track_id not in self.track_states:
            self.track_states[track_id] = TrackState(track_id=track_id)
        
        state = self.track_states[track_id]
        
        # 位置与ROI的关系（优先掩码，其次框，质心兜底）
        overlap_bbox = self.roi_manager.calculate_overlap_ratio(track.bbox.to_xyxy())
        overlap_mask = 0.0
        if hasattr(track, 'mask') and track.mask:
            try:
                overlap_mask = self.roi_manager.calculate_mask_overlap_ratio(track.mask)
            except Exception:
                overlap_mask = 0.0
        center_inside = self.roi_manager.is_point_inside(track.center)
        overlap_ratio = max(overlap_mask, overlap_bbox)
        # 任意掩码像素进入或质心进入即认为在内，提升召回
        is_inside_now = (overlap_ratio >= self.inside_tau_in) or center_inside or (overlap_mask > 0.0)
        
        # 记录历史
        self.track_history[track_id].append({
            'frame_id': frame_id,
            'timestamp': current_time,
            'center': track.center,
            'overlap_ratio': overlap_ratio,
            'is_inside': is_inside_now,
            'bbox': track.bbox.to_xyxy(),
            'confidence': track.confidence,
            'class_id': track.class_id,
            'class_name': track.class_name,
            'overlap_bbox': overlap_bbox,
            'overlap_mask': overlap_mask,
            'center_inside': center_inside
        })
        
        # 检查是否满足最小跟踪长度
        if len(self.track_history[track_id]) < self.min_track_length:
            return events
        
        # 计算到ROI质心的距离
        distance_to_roi = self.roi_manager.distance_to_centroid(track.center)
        
        # 检查入桶事件
        if self._check_enter_event(track, state, current_time, distance_to_roi):
            event = self._create_enter_event(track, frame_id, current_time)
            if event:
                events.append(event)
                state.last_event_time = current_time
                print(f"🎯 检测到入桶事件: Track {track_id} ({track.class_name}) - 总入桶数: {len(self.recorded_into_bin_tracks)}")
        
        # 更新状态
        state.is_inside = is_inside_now
        state.last_center = track.center
        state.last_distance_to_roi = distance_to_roi
        
        if is_inside_now:
            state.inside_frames += 1
            state.outside_frames = 0
        else:
            state.outside_frames += 1
            if state.outside_frames > 3:  # 连续3帧在外面才重置inside_frames
                state.inside_frames = 0
        
        return events
    
    def _check_enter_event(self, track: Track, state: TrackState, current_time: float, 
                          distance_to_roi: float) -> bool:
        """检查是否触发入桶事件 - 接触ROI即触发，同一物体只记录一次"""
        track_id = track.track_id
        history = list(self.track_history[track_id])
        
        # 1. 检查是否已经记录过这个轨迹的入桶事件
        if track_id in self.recorded_into_bin_tracks:
            return False
        
        # 2. 检查是否接触ROI（掩码重叠>0 或 质心在ROI内 或 bbox重叠>0）
        current_frame = history[-1] if history else None
        if not current_frame:
            return False
            
        # 接触条件：掩码有重叠 或 质心在ROI内 或 bbox有重叠
        has_mask_contact = current_frame['overlap_mask'] > 0.0
        has_center_contact = current_frame['center_inside']
        has_bbox_contact = current_frame['overlap_bbox'] > 0.0
        
        is_contacting_roi = has_mask_contact or has_center_contact or has_bbox_contact
        
        if not is_contacting_roi:
            return False
        
        # 3. 检查冷却时间（防止同一帧内重复触发）
        if state.last_event_time and (current_time - state.last_event_time) < self.cooldown_sec:
            return False
        
        # 4. 满足条件，记录这个轨迹已触发入桶事件
        self.recorded_into_bin_tracks.add(track_id)
        
        print(f"🎯 轨迹 {track_id} 接触ROI触发入桶事件:")
        print(f"   掩码重叠: {current_frame['overlap_mask']:.3f}")
        print(f"   质心在ROI内: {current_frame['center_inside']}")
        print(f"   框重叠: {current_frame['overlap_bbox']:.3f}")
        
        return True
    
    def _check_boundary_crossing(self, history_segment: List[Dict]) -> bool:
        """检查是否真正穿越了ROI边界"""
        if len(history_segment) < 2:
            return False
        
        prev_center = history_segment[0]['center']
        curr_center = history_segment[1]['center']
        
        # 检查线段是否与ROI边界相交
        if not self.roi_manager.polygon:
            return False
        
        try:
            from shapely.geometry import LineString
            movement_line = LineString([prev_center, curr_center])
            roi_boundary = self.roi_manager.polygon.boundary
            
            # 检查是否相交
            return movement_line.intersects(roi_boundary)
        except Exception:
            # 如果Shapely计算失败，使用简单检查
            prev_inside = self.roi_manager.is_point_inside(prev_center)
            curr_inside = self.roi_manager.is_point_inside(curr_center)
            return prev_inside != curr_inside
    
    def _check_temporal_consistency(self, track_id: int) -> bool:
        """检查时间一致性（这是一个简化版本，实际应该预测未来帧）"""
        # 由于我们无法预测未来，这里检查过去的一致性
        history = list(self.track_history[track_id])
        
        if len(history) < self.m_window:
            return True  # 不够历史数据时假设通过
        
        # 检查最近M帧中有多少帧在内部
        recent_frames = history[-self.m_window:]
        inside_count = sum(1 for frame in recent_frames if frame['is_inside'])
        
        return inside_count >= self.n_consist
    
    def _create_enter_event(self, track: Track, frame_id: int, current_time: float) -> Optional[BinEvent]:
        """创建入桶事件"""
        try:
            # 计算交叉点（简化为当前中心点）
            cross_point = track.center
            
            # 如果有ROI，尝试计算更精确的交叉点
            roi_name = self.roi_manager.current_roi.name if self.roi_manager.current_roi else "unknown"
            
            event = BinEvent(
                timestamp=current_time,
                event_type=EventType.ENTER,
                track_id=track.track_id,
                class_id=track.class_id,
                class_name=track.class_name,
                confidence=track.confidence,
                bbox=track.bbox.to_xyxy(),
                cross_point=cross_point,
                frame_id=frame_id,
                inventory_count=self.inventory_count + 1,  # 预期的新库存数
                roi_name=roi_name
            )
            
            self.events.append(event)
            return event
            
        except Exception as e:
            print(f"❌ 创建事件失败: {e}")
            return None
    
    def _cleanup_inactive_tracks(self, active_track_ids: set):
        """清理不活跃的跟踪"""
        inactive_ids = []
        
        for track_id in self.track_states:
            if track_id not in active_track_ids:
                inactive_ids.append(track_id)
        
        # 删除不活跃的跟踪（保留一段时间的历史）
        current_time = time.time()
        for track_id in inactive_ids:
            if track_id in self.track_history:
                history = self.track_history[track_id]
                if history and (current_time - history[-1]['timestamp']) > 5.0:  # 5秒后清理
                    del self.track_history[track_id]
                    del self.track_states[track_id]
    
    def manual_empty(self, timestamp: Optional[float] = None) -> BinEvent:
        """手动清空库存"""
        if timestamp is None:
            timestamp = time.time()
        
        self.inventory_count = 0
        
        event = BinEvent(
            timestamp=timestamp,
            event_type=EventType.EMPTY,
            track_id=0,  # 手动操作使用特殊ID
            class_id=-1,
            class_name="manual",
            confidence=1.0,
            bbox=[0, 0, 0, 0],
            cross_point=None,
            frame_id=self.frame_count,
            inventory_count=0,
            roi_name=self.roi_manager.current_roi.name if self.roi_manager.current_roi else "unknown"
        )
        
        self.events.append(event)
        print(f"🗑️ 手动清空库存 - 当前库存: {self.inventory_count}")
        return event
    
    def save_events(self, output_path: str) -> bool:
        """保存事件到JSONL文件"""
        try:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                for event in self.events:
                    f.write(json.dumps(event.to_dict(), ensure_ascii=False) + '\n')
            
            print(f"✅ 事件已保存: {output_path} ({len(self.events)} 个事件)")
            return True
            
        except Exception as e:
            print(f"❌ 保存事件失败: {e}")
            return False
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "total_events": self.total_events,
            "current_inventory": self.inventory_count,
            "active_tracks": len(self.track_states),
            "frame_count": self.frame_count,
            "events_by_type": {
                event_type.value: sum(1 for e in self.events if e.event_type == event_type)
                for event_type in EventType
            },
            "events_by_class": {
                class_name: sum(1 for e in self.events if e.class_name == class_name and e.event_type == EventType.ENTER)
                for class_name in set(e.class_name for e in self.events if e.event_type == EventType.ENTER)
            }
        }
    
    def reset(self):
        """重置事件引擎"""
        self.track_states.clear()
        self.track_history.clear()
        self.events.clear()
        self.inventory_count = 0
        self.total_events = 0
        self.frame_count = 0
        print("🔄 事件引擎已重置")


class EventLogger:
    """事件日志记录器"""
    
    def __init__(self, log_path: str):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 如果文件不存在，创建空文件
        if not self.log_path.exists():
            self.log_path.touch()
    
    def log_event(self, event: BinEvent):
        """记录单个事件"""
        try:
            with open(self.log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(event.to_dict(), ensure_ascii=False) + '\n')
        except Exception as e:
            print(f"❌ 记录事件失败: {e}")
    
    def load_events(self) -> List[BinEvent]:
        """加载所有事件"""
        events = []
        
        try:
            with open(self.log_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        event_data = json.loads(line)
                        # 转换回BinEvent对象（需要一些字段映射）
                        event = BinEvent(
                            timestamp=event_data['t'],
                            event_type=EventType(event_data['type']),
                            track_id=event_data['track_id'],
                            class_id=event_data.get('class_id', 0),
                            class_name=event_data['cls'],
                            confidence=event_data['conf'],
                            bbox=event_data['bbox'],
                            cross_point=event_data.get('cross_pt'),
                            frame_id=event_data['frame'],
                            inventory_count=event_data['inventory'],
                            roi_name=event_data.get('roi', 'unknown')
                        )
                        events.append(event)
        except Exception as e:
            print(f"❌ 加载事件失败: {e}")
        
        return events


if __name__ == "__main__":
    # 测试代码
    from .roi import ROIManager
    
    # 创建测试ROI
    roi_manager = ROIManager()
    
    # 创建事件引擎
    config = {
        'n_consist': 3,
        'm_window': 5,
        'cooldown_sec': 2.0,
        'inside_tau_in': 0.30,
        'inside_tau_out': 0.20,
        'min_track_length': 5,
        'direction_check': True
    }
    
    engine = EventEngine(config, roi_manager)
    print(f"事件引擎统计: {engine.get_statistics()}")
