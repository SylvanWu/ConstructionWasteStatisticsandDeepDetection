"""
ROI (感兴趣区域) 管理模块

提供多边形ROI的创建、保存、加载和几何计算功能。
"""

import json
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from shapely.geometry import Polygon, Point
from shapely.ops import transform

from schemas import ROI, Point as PointType


class ROIManager:
    """ROI管理器"""
    
    def __init__(self):
        self.current_roi: Optional[ROI] = None
        self.polygon: Optional[Polygon] = None
        
    def load_roi(self, roi_path: str) -> bool:
        """
        从JSON文件加载ROI
        
        Args:
            roi_path: ROI文件路径
            
        Returns:
            bool: 加载是否成功
        """
        try:
            with open(roi_path, 'r', encoding='utf-8') as f:
                roi_data = json.load(f)
            
            self.current_roi = ROI(**roi_data)
            self.polygon = Polygon(self.current_roi.points)
            
            print(f"✅ ROI加载成功: {roi_path}")
            print(f"   名称: {self.current_roi.name}")
            print(f"   顶点数: {len(self.current_roi.points)}")
            return True
            
        except Exception as e:
            print(f"❌ ROI加载失败: {e}")
            return False
    
    def save_roi(self, roi_path: str) -> bool:
        """
        保存ROI到JSON文件
        
        Args:
            roi_path: 保存路径
            
        Returns:
            bool: 保存是否成功
        """
        if not self.current_roi:
            print("❌ 没有ROI可保存")
            return False
            
        try:
            # 确保目录存在
            Path(roi_path).parent.mkdir(parents=True, exist_ok=True)
            
            with open(roi_path, 'w', encoding='utf-8') as f:
                json.dump(self.current_roi.dict(), f, indent=2, ensure_ascii=False)
            
            print(f"✅ ROI保存成功: {roi_path}")
            return True
            
        except Exception as e:
            print(f"❌ ROI保存失败: {e}")
            return False
    
    def create_roi_interactive(self, image_path: str, roi_name: str = "bin_roi") -> bool:
        """
        交互式创建ROI
        
        Args:
            image_path: 背景图像路径
            roi_name: ROI名称
            
        Returns:
            bool: 创建是否成功
        """
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ 无法读取图像: {image_path}")
            return False
        
        h, w = image.shape[:2]
        
        # 创建ROI绘制器
        drawer = ROIDrawer(image.copy())
        points = drawer.draw()
        
        if len(points) < 3:
            print("❌ 需要至少3个点来定义多边形")
            return False
        
        # 创建ROI对象
        self.current_roi = ROI(
            name=roi_name,
            points=points,
            image_size=(w, h)
        )
        self.polygon = Polygon(points)
        
        print(f"✅ ROI创建成功: {len(points)}个顶点")
        return True
    
    def is_point_inside(self, point: PointType) -> bool:
        """
        检查点是否在ROI内
        
        Args:
            point: 点坐标 (x, y)
            
        Returns:
            bool: 是否在ROI内
        """
        if not self.polygon:
            return False
        
        return self.polygon.contains(Point(point))
    
    def calculate_overlap_ratio(self, bbox: List[float]) -> float:
        """
        计算边界框与ROI的重叠比例（矩形版，兜底）
        """
        if not self.polygon:
            return 0.0
        
        x1, y1, x2, y2 = bbox
        bbox_polygon = Polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
        
        try:
            intersection = self.polygon.intersection(bbox_polygon)
            intersection_area = intersection.area
            bbox_area = bbox_polygon.area
            
            if bbox_area == 0:
                return 0.0
            
            return intersection_area / bbox_area
            
        except Exception:
            return 0.0

    def calculate_mask_overlap_ratio(self, mask_polygon_points: List[Tuple[float, float]]) -> float:
        """
        使用分割掩码多边形与ROI的重叠比例

        Args:
            mask_polygon_points: 掩码多边形点列表 [[x,y], ...]

        Returns:
            float: 重叠比例 (0.0-1.0)，按 掩码∩ROI / 掩码面积
        """
        if not self.polygon or not mask_polygon_points or len(mask_polygon_points) < 3:
            return 0.0

        try:
            mask_poly = Polygon(mask_polygon_points)
            if not mask_poly.is_valid or mask_poly.area == 0:
                return 0.0

            inter = self.polygon.intersection(mask_poly)
            return float(inter.area / mask_poly.area) if mask_poly.area > 0 else 0.0
        except Exception:
            return 0.0
    
    def distance_to_centroid(self, point: PointType) -> float:
        """
        计算点到ROI质心的距离
        
        Args:
            point: 点坐标 (x, y)
            
        Returns:
            float: 距离
        """
        if not self.current_roi:
            return float('inf')
        
        centroid = self.current_roi.centroid
        return np.sqrt((point[0] - centroid[0])**2 + (point[1] - centroid[1])**2)
    
    def draw_roi(self, image: np.ndarray, color: Tuple[int, int, int] = (0, 255, 0), 
                 thickness: int = 3, alpha: float = 0.2) -> np.ndarray:
        """
        在图像上绘制ROI
        
        Args:
            image: 输入图像
            color: 绘制颜色 (BGR)
            thickness: 线条粗细
            alpha: 填充透明度
            
        Returns:
            np.ndarray: 绘制后的图像
        """
        if not self.current_roi:
            return image
        
        overlay = image.copy()
        
        # 转换点格式
        points = np.array(self.current_roi.points, dtype=np.int32)
        
        # 绘制填充多边形
        cv2.fillPoly(overlay, [points], color)
        
        # 混合透明度
        result = cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)
        
        # 绘制边框
        cv2.polylines(result, [points], True, color, thickness)
        
        # 绘制ROI名称
        centroid = self.current_roi.centroid
        cv2.putText(result, self.current_roi.name, 
                   (int(centroid[0]), int(centroid[1])), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        
        return result


class ROIDrawer:
    """交互式ROI绘制器"""
    
    def __init__(self, image: np.ndarray):
        self.image = image
        self.points: List[Tuple[int, int]] = []
        self.temp_image = image.copy()
        
    def mouse_callback(self, event, x, y, flags, param):
        """鼠标回调函数"""
        if event == cv2.EVENT_LBUTTONDOWN:
            # 添加点
            self.points.append((x, y))
            print(f"添加点: ({x}, {y}) - 总计 {len(self.points)} 个点")
            
            # 重绘
            self.redraw()
            
        elif event == cv2.EVENT_RBUTTONDOWN:
            # 完成绘制
            if len(self.points) >= 3:
                print(f"ROI绘制完成: {len(self.points)} 个顶点")
                cv2.destroyAllWindows()
            else:
                print("需要至少3个点！")
    
    def redraw(self):
        """重新绘制图像"""
        self.temp_image = self.image.copy()
        
        # 绘制已添加的点
        for i, point in enumerate(self.points):
            cv2.circle(self.temp_image, point, 5, (0, 255, 0), -1)
            cv2.putText(self.temp_image, str(i+1), 
                       (point[0] + 10, point[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # 绘制连线
        if len(self.points) > 1:
            for i in range(len(self.points) - 1):
                cv2.line(self.temp_image, self.points[i], self.points[i+1], (0, 255, 0), 2)
        
        # 绘制闭合线（如果有足够的点）
        if len(self.points) > 2:
            cv2.line(self.temp_image, self.points[-1], self.points[0], (0, 255, 0), 2)
            
            # 填充多边形（半透明）
            overlay = self.temp_image.copy()
            points_array = np.array(self.points, dtype=np.int32)
            cv2.fillPoly(overlay, [points_array], (0, 255, 0))
            self.temp_image = cv2.addWeighted(self.temp_image, 0.8, overlay, 0.2, 0)
        
        cv2.imshow('ROI绘制器', self.temp_image)
    
    def draw(self) -> List[Tuple[float, float]]:
        """
        开始交互式绘制
        
        Returns:
            List[Tuple[float, float]]: 绘制的点列表
        """
        print("=== ROI交互式绘制器 ===")
        print("左键点击: 添加顶点")
        print("右键点击: 完成绘制")
        print("ESC键: 取消绘制")
        print("请在图像上点击以定义多边形顶点...")
        
        cv2.namedWindow('ROI绘制器', cv2.WINDOW_NORMAL)
        cv2.imshow('ROI绘制器', self.image)
        cv2.setMouseCallback('ROI绘制器', self.mouse_callback)
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC键
                print("绘制已取消")
                cv2.destroyAllWindows()
                return []
            elif key == ord('q'):
                break
                
        cv2.destroyAllWindows()
        
        # 转换为float类型
        return [(float(x), float(y)) for x, y in self.points]


def create_roi_from_image(image_path: str, roi_name: str = "bin_roi") -> Optional[str]:
    """
    从图像创建ROI的便捷函数
    
    Args:
        image_path: 图像路径
        roi_name: ROI名称
        
    Returns:
        Optional[str]: ROI文件路径，失败返回None
    """
    roi_manager = ROIManager()
    
    if roi_manager.create_roi_interactive(image_path, roi_name):
        roi_path = f"roi_{roi_name}.json"
        if roi_manager.save_roi(roi_path):
            return roi_path
    
    return None


if __name__ == "__main__":
    # 测试代码
    import sys
    
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        roi_path = create_roi_from_image(image_path)
        if roi_path:
            print(f"ROI已保存到: {roi_path}")
        else:
            print("ROI创建失败")
    else:
        print("用法: python roi.py <image_path>")
