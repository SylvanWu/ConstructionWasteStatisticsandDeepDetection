"""
数据模式定义 - Pydantic模型

定义所有数据结构的验证模式，确保数据一致性。
"""

from typing import List, Tuple, Optional, Any, Dict, Union
from pydantic import BaseModel, Field, validator
from datetime import datetime
from enum import Enum
import numpy as np


class BBox(BaseModel):
    """边界框模型"""
    x1: float = Field(ge=0, description="左上角x坐标")
    y1: float = Field(ge=0, description="左上角y坐标") 
    x2: float = Field(ge=0, description="右下角x坐标")
    y2: float = Field(ge=0, description="右下角y坐标")
    
    @validator('x2')
    def x2_must_be_greater_than_x1(cls, v, values):
        if 'x1' in values and v <= values['x1']:
            raise ValueError('x2 must be greater than x1')
        return v
        
    @validator('y2') 
    def y2_must_be_greater_than_y1(cls, v, values):
        if 'y1' in values and v <= values['y1']:
            raise ValueError('y2 must be greater than y1')
        return v
    
    @property
    def center(self) -> Tuple[float, float]:
        """计算边界框中心点"""
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)
    
    @property
    def area(self) -> float:
        """计算边界框面积"""
        return (self.x2 - self.x1) * (self.y2 - self.y1)
    
    def to_xyxy(self) -> List[float]:
        """转换为xyxy格式"""
        return [self.x1, self.y1, self.x2, self.y2]


class Detection(BaseModel):
    """检测结果模型"""
    class_id: int = Field(ge=0, description="类别ID")
    class_name: str = Field(description="类别名称")
    confidence: float = Field(ge=0.0, le=1.0, description="置信度")
    bbox: BBox = Field(description="边界框")
    mask: Optional[List[List[float]]] = Field(None, description="分割掩码")
    
    
class Track(BaseModel):
    """跟踪结果模型"""
    track_id: int = Field(ge=1, description="跟踪ID")
    class_id: int = Field(ge=0, description="类别ID")
    class_name: str = Field(description="类别名称")
    confidence: float = Field(ge=0.0, le=1.0, description="置信度")
    bbox: BBox = Field(description="边界框")
    center: Tuple[float, float] = Field(description="中心点坐标")
    frame_id: int = Field(ge=0, description="帧ID")
    timestamp: float = Field(description="时间戳")
    is_active: bool = Field(True, description="是否活跃")
    mask: Optional[List[List[float]]] = Field(None, description="分割掩码多边形")


class ROI(BaseModel):
    """感兴趣区域模型"""
    name: str = Field(description="ROI名称")
    points: List[Tuple[float, float]] = Field(min_items=3, description="多边形顶点")
    image_size: Tuple[int, int] = Field(description="图像尺寸 (width, height)")
    
    @validator('points')
    def validate_polygon(cls, v):
        if len(v) < 3:
            raise ValueError('Polygon must have at least 3 points')
        return v
    
    @property
    def centroid(self) -> Tuple[float, float]:
        """计算多边形质心"""
        x_coords = [p[0] for p in self.points]
        y_coords = [p[1] for p in self.points]
        return (sum(x_coords) / len(x_coords), sum(y_coords) / len(y_coords))


class EventType(str, Enum):
    """事件类型枚举"""
    ENTER = "enter"
    EXIT = "exit"
    EMPTY = "empty"
    

class BinEvent(BaseModel):
    """入桶事件模型"""
    timestamp: float = Field(description="事件时间戳 (Unix时间)")
    event_type: EventType = Field(description="事件类型")
    track_id: int = Field(ge=1, description="跟踪ID")
    class_id: int = Field(ge=0, description="类别ID")
    class_name: str = Field(description="类别名称")
    confidence: float = Field(ge=0.0, le=1.0, description="置信度")
    bbox: List[float] = Field(min_items=4, max_items=4, description="边界框[x1,y1,x2,y2]")
    cross_point: Optional[Tuple[float, float]] = Field(None, description="交叉点坐标")
    frame_id: int = Field(ge=0, description="帧ID")
    inventory_count: int = Field(ge=0, description="当前库存计数")
    roi_name: str = Field(description="ROI区域名称")
    
    @validator('timestamp')
    def validate_timestamp(cls, v):
        if v <= 0:
            raise ValueError('Timestamp must be positive')
        return v
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式，用于JSON序列化"""
        return {
            "t": self.timestamp,
            "type": self.event_type.value,
            "track_id": self.track_id,
            "cls": self.class_name,
            "conf": self.confidence,
            "bbox": self.bbox,
            "cross_pt": self.cross_point,
            "frame": self.frame_id,
            "inventory": self.inventory_count,
            "roi": self.roi_name
        }


class TrackState(BaseModel):
    """跟踪状态模型"""
    track_id: int = Field(ge=1, description="跟踪ID")
    is_inside: bool = Field(False, description="是否在ROI内")
    inside_frames: int = Field(0, description="在ROI内的帧数")
    outside_frames: int = Field(0, description="在ROI外的帧数") 
    last_center: Optional[Tuple[float, float]] = Field(None, description="上一帧中心点")
    last_distance_to_roi: Optional[float] = Field(None, description="到ROI质心的距离")
    last_event_time: Optional[float] = Field(None, description="上次事件时间")
    entry_direction_confirmed: bool = Field(False, description="入场方向已确认")
    
    
class SystemStats(BaseModel):
    """系统统计模型"""
    total_detections: int = Field(0, description="总检测数")
    total_tracks: int = Field(0, description="总跟踪数")
    total_events: int = Field(0, description="总事件数")
    current_inventory: int = Field(0, description="当前库存")
    fps: float = Field(0.0, description="处理帧率")
    frame_count: int = Field(0, description="处理帧数")
    start_time: float = Field(description="开始时间")
    
    @property
    def uptime(self) -> float:
        """运行时间"""
        import time
        return time.time() - self.start_time


class Config(BaseModel):
    """配置模型"""
    detector: Dict[str, Any] = Field(description="检测器配置")
    tracker: Dict[str, Any] = Field(description="跟踪器配置")
    events: Dict[str, Any] = Field(description="事件配置")
    roi: Dict[str, Any] = Field(description="ROI配置")
    viz: Dict[str, Any] = Field(description="可视化配置")
    output: Dict[str, Any] = Field(description="输出配置")
    
    
# 类型别名
Point = Tuple[float, float]
Polygon = List[Point]
BBoxXYXY = List[float]  # [x1, y1, x2, y2]
