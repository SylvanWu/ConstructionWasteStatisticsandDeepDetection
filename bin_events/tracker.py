"""
目标跟踪模块

封装ByteTrack和OC-SORT跟踪算法，提供统一的跟踪接口。
"""

import numpy as np
from typing import List, Dict, Optional, Any, Tuple
import time

try:
    from yolox.tracker.byte_tracker import BYTETracker
    BYTETRACK_AVAILABLE = True
except ImportError:
    BYTETRACK_AVAILABLE = False
    print("⚠️ ByteTracker not available, using simple tracker")

from schemas import Detection, Track, BBox


class SimpleTracker:
    """简单的跟踪器实现 (当ByteTracker不可用时的后备方案)"""
    
    def __init__(self, max_disappeared: int = 30, max_distance: float = 100):
        self.next_id = 1
        self.tracks: Dict[int, Dict] = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
    
    def update(self, detections: List[Detection], frame_id: int = 0) -> List[Track]:
        """更新跟踪器"""
        current_time = time.time()
        
        # 计算检测框的中心点
        det_centers = []
        for det in detections:
            center = det.bbox.center
            det_centers.append(center)
        
        # 如果没有现有跟踪，为所有检测创建新跟踪
        if not self.tracks:
            tracks = []
            for i, det in enumerate(detections):
                track_id = self.next_id
                self.next_id += 1
                
                self.tracks[track_id] = {
                    'center': det_centers[i],
                    'class_id': det.class_id,
                    'class_name': det.class_name,
                    'confidence': det.confidence,
                    'bbox': det.bbox,
                    'disappeared': 0,
                    'last_seen': current_time
                }
                
                tracks.append(Track(
                    track_id=track_id,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    confidence=det.confidence,
                    bbox=det.bbox,
                    center=det_centers[i],
                    frame_id=frame_id,
                    timestamp=current_time,
                    is_active=True,
                    mask=getattr(det, 'mask', None)
                ))
            
            return tracks
        
        # 计算距离矩阵
        track_ids = list(self.tracks.keys())
        track_centers = [self.tracks[tid]['center'] for tid in track_ids]
        
        distances = self._calculate_distances(track_centers, det_centers)
        
        # 匹配跟踪和检测
        matched_tracks, unmatched_dets, unmatched_tracks = self._assign_detections(
            distances, track_ids, detections
        )
        
        tracks = []
        
        # 更新匹配的跟踪
        for track_idx, det_idx in matched_tracks:
            track_id = track_ids[track_idx]
            det = detections[det_idx]
            
            self.tracks[track_id].update({
                'center': det_centers[det_idx],
                'class_id': det.class_id,
                'class_name': det.class_name,
                'confidence': det.confidence,
                'bbox': det.bbox,
                'disappeared': 0,
                'last_seen': current_time
            })
            
            tracks.append(Track(
                track_id=track_id,
                class_id=det.class_id,
                class_name=det.class_name,
                confidence=det.confidence,
                bbox=det.bbox,
                center=det_centers[det_idx],
                frame_id=frame_id,
                timestamp=current_time,
                is_active=True,
                mask=getattr(det, 'mask', None)
            ))
        
        # 为未匹配的检测创建新跟踪
        for det_idx in unmatched_dets:
            track_id = self.next_id
            self.next_id += 1
            det = detections[det_idx]
            
            self.tracks[track_id] = {
                'center': det_centers[det_idx],
                'class_id': det.class_id,
                'class_name': det.class_name,
                'confidence': det.confidence,
                'bbox': det.bbox,
                'disappeared': 0,
                'last_seen': current_time
            }
            
            tracks.append(Track(
                track_id=track_id,
                class_id=det.class_id,
                class_name=det.class_name,
                confidence=det.confidence,
                bbox=det.bbox,
                center=det_centers[det_idx],
                frame_id=frame_id,
                timestamp=current_time,
                is_active=True,
                mask=getattr(det, 'mask', None)
            ))
        
        # 标记未匹配的跟踪为消失
        for track_idx in unmatched_tracks:
            track_id = track_ids[track_idx]
            self.tracks[track_id]['disappeared'] += 1
        
        # 删除消失太久的跟踪
        to_delete = []
        for track_id in self.tracks:
            if self.tracks[track_id]['disappeared'] > self.max_disappeared:
                to_delete.append(track_id)
        
        for track_id in to_delete:
            del self.tracks[track_id]
        
        return tracks
    
    def _calculate_distances(self, track_centers, det_centers):
        """计算距离矩阵"""
        if not track_centers or not det_centers:
            return np.array([])
        
        distances = np.zeros((len(track_centers), len(det_centers)))
        
        for i, track_center in enumerate(track_centers):
            for j, det_center in enumerate(det_centers):
                distances[i, j] = np.sqrt(
                    (track_center[0] - det_center[0])**2 + 
                    (track_center[1] - det_center[1])**2
                )
        
        return distances
    
    def _assign_detections(self, distances, track_ids, detections):
        """分配检测到跟踪"""
        if distances.size == 0:
            return [], list(range(len(detections))), list(range(len(track_ids)))
        
        matched_tracks = []
        unmatched_dets = list(range(len(detections)))
        unmatched_tracks = list(range(len(track_ids)))
        
        # 简单的贪心匹配
        used_track_indices = set()
        used_det_indices = set()
        
        # 按距离排序
        flat_indices = np.unravel_index(np.argsort(distances, axis=None), distances.shape)
        
        for track_idx, det_idx in zip(flat_indices[0], flat_indices[1]):
            if track_idx in used_track_indices or det_idx in used_det_indices:
                continue
            
            if distances[track_idx, det_idx] <= self.max_distance:
                matched_tracks.append((track_idx, det_idx))
                used_track_indices.add(track_idx)
                used_det_indices.add(det_idx)
        
        # 更新未匹配列表
        unmatched_dets = [i for i in range(len(detections)) if i not in used_det_indices]
        unmatched_tracks = [i for i in range(len(track_ids)) if i not in used_track_indices]
        
        return matched_tracks, unmatched_dets, unmatched_tracks


class ByteTrackWrapper:
    """ByteTracker包装器"""
    
    def __init__(self, frame_rate: int = 30, track_thresh: float = 0.6, 
                 track_buffer: int = 30, match_thresh: float = 0.8):
        if not BYTETRACK_AVAILABLE:
            raise ImportError("ByteTracker not available")
        
        # 创建ByteTracker参数对象
        class Args:
            def __init__(self):
                self.track_thresh = track_thresh
                self.track_buffer = track_buffer
                self.match_thresh = match_thresh
                self.mot20 = False
        
        self.args = Args()
        self.tracker = BYTETracker(self.args, frame_rate=frame_rate)
        self.class_names = {}
    
    def update(self, detections: List[Detection], frame_id: int = 0) -> List[Track]:
        """更新跟踪器"""
        if not detections:
            # 即使没有检测也要更新跟踪器
            online_targets = self.tracker.update(
                np.empty((0, 6)), [1080, 1920], [1080, 1920]  # 假设图像尺寸
            )
            return []
        
        # 转换检测格式为ByteTracker需要的格式
        dets = []
        for det in detections:
            bbox = det.bbox.to_xyxy()
            # ByteTracker需要 [x1, y1, x2, y2, score, class_id]
            dets.append(bbox + [det.confidence, det.class_id])
            self.class_names[det.class_id] = det.class_name
        
        dets_array = np.array(dets)
        
        # 更新跟踪器
        online_targets = self.tracker.update(dets_array, [1080, 1920], [1080, 1920])
        
        # 转换为Track对象
        tracks = []
        current_time = time.time()
        
        for target in online_targets:
            if hasattr(target, 'track_id') and hasattr(target, 'tlbr'):
                track_id = target.track_id
                x1, y1, x2, y2 = target.tlbr
                score = target.score if hasattr(target, 'score') else 0.8
                class_id = target.class_id if hasattr(target, 'class_id') else 0
                class_name = self.class_names.get(class_id, f"class_{class_id}")
                
                bbox = BBox(x1=x1, y1=y1, x2=x2, y2=y2)
                center = bbox.center
                
                tracks.append(Track(
                    track_id=track_id,
                    class_id=class_id,
                    class_name=class_name,
                    confidence=score,
                    bbox=bbox,
                    center=center,
                    frame_id=frame_id,
                    timestamp=current_time,
                    is_active=True
                ))
        
        return tracks


class TrackerManager:
    """跟踪器管理器"""
    
    def __init__(self, tracker_type: str = "bytetrack", **kwargs):
        self.tracker_type = tracker_type.lower()
        self.tracker = None
        
        if self.tracker_type == "bytetrack" and BYTETRACK_AVAILABLE:
            try:
                self.tracker = ByteTrackWrapper(**kwargs)
                print("✅ ByteTracker初始化成功")
            except Exception as e:
                print(f"⚠️ ByteTracker初始化失败: {e}")
                print("使用简单跟踪器作为后备")
                self.tracker = SimpleTracker()
                self.tracker_type = "simple"
        else:
            self.tracker = SimpleTracker()
            self.tracker_type = "simple"
            print("✅ 简单跟踪器初始化成功")
    
    def update(self, detections: List[Detection], frame_id: int = 0) -> List[Track]:
        """更新跟踪器"""
        if self.tracker is None:
            return []
        
        return self.tracker.update(detections, frame_id)
    
    def get_tracker_info(self) -> Dict[str, Any]:
        """获取跟踪器信息"""
        return {
            "type": self.tracker_type,
            "available": self.tracker is not None,
            "bytetrack_available": BYTETRACK_AVAILABLE
        }


# 便捷函数
def create_tracker(config: Dict[str, Any]) -> TrackerManager:
    """
    根据配置创建跟踪器
    
    Args:
        config: 跟踪器配置
        
    Returns:
        TrackerManager: 跟踪器管理器
    """
    tracker_type = config.get("type", "bytetrack")
    
    kwargs = {}
    if "track_thresh" in config:
        kwargs["track_thresh"] = config["track_thresh"]
    if "track_buffer" in config:
        kwargs["track_buffer"] = config["track_buffer"]
    if "match_thresh" in config:
        kwargs["match_thresh"] = config["match_thresh"]
    if "frame_rate" in config:
        kwargs["frame_rate"] = config["frame_rate"]
    
    return TrackerManager(tracker_type, **kwargs)


if __name__ == "__main__":
    # 测试代码
    tracker = TrackerManager("simple")
    print(f"跟踪器信息: {tracker.get_tracker_info()}")
    
    # 模拟一些检测
    detections = [
        Detection(
            class_id=0,
            class_name="bin",
            confidence=0.9,
            bbox=BBox(x1=100, y1=100, x2=200, y2=200)
        ),
        Detection(
            class_id=1,
            class_name="plastic",
            confidence=0.8,
            bbox=BBox(x1=300, y1=150, x2=400, y2=250)
        )
    ]
    
    tracks = tracker.update(detections, frame_id=1)
    print(f"跟踪结果: {len(tracks)} 个目标")
    for track in tracks:
        print(f"  Track {track.track_id}: {track.class_name} @ {track.center}")
