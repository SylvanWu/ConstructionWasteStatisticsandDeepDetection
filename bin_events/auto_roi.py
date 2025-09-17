"""
自动ROI生成模块

基于YOLO检测结果自动生成桶的ROI区域，无需手动标注。
"""

import cv2
import numpy as np
import json
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
from ultralytics import YOLO

from schemas import ROI, Point as PointType
from roi import ROIManager


class AutoROIGenerator:
    """自动ROI生成器"""
    
    def __init__(self, model_path: str):
        """
        初始化自动ROI生成器
        
        Args:
            model_path: YOLO模型权重路径
        """
        self.model = YOLO(model_path)
        self.roi_manager = ROIManager()
        
        print(f"✅ 自动ROI生成器初始化完成")
        print(f"   模型: {model_path}")
        print(f"   类别: {list(self.model.names.values())}")
    
    def detect_bin(self, image: np.ndarray, conf_threshold: float = 0.5) -> Optional[Dict[str, Any]]:
        """
        检测图像中的桶
        
        Args:
            image: 输入图像
            conf_threshold: 置信度阈值
            
        Returns:
            Optional[Dict]: 桶的检测信息，未检测到返回None
        """
        try:
            # 执行检测
            results = self.model(image, conf=conf_threshold, verbose=False)
            
            if not results or len(results) == 0:
                return None
            
            result = results[0]
            
            if result.boxes is None or len(result.boxes) == 0:
                return None
            
            # 查找桶 (class_id = 0)
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            
            # 找到置信度最高的桶
            best_bin = None
            best_conf = 0.0
            
            for i in range(len(boxes)):
                if class_ids[i] == 0:  # bin类别
                    if confidences[i] > best_conf:
                        best_conf = confidences[i]
                        best_bin = {
                            'bbox': boxes[i],
                            'confidence': confidences[i],
                            'class_id': class_ids[i],
                            'class_name': self.model.names[class_ids[i]]
                        }
            
            return best_bin
            
        except Exception as e:
            print(f"❌ 桶检测失败: {e}")
            return None
    
    def bbox_to_polygon(self, bbox: np.ndarray, expand_ratio: float = 0.1) -> List[Tuple[float, float]]:
        """
        将边界框转换为多边形ROI
        
        Args:
            bbox: 边界框 [x1, y1, x2, y2]
            expand_ratio: 扩展比例，用于增加ROI区域
            
        Returns:
            List[Tuple[float, float]]: 多边形顶点列表
        """
        x1, y1, x2, y2 = bbox
        
        # 计算中心点和尺寸
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        width = x2 - x1
        height = y2 - y1
        
        # 扩展边界框
        expand_w = width * expand_ratio
        expand_h = height * expand_ratio
        
        new_x1 = max(0, x1 - expand_w)
        new_y1 = max(0, y1 - expand_h)
        new_x2 = x2 + expand_w
        new_y2 = y2 + expand_h
        
        # 创建矩形多边形（4个顶点）
        polygon = [
            (new_x1, new_y1),  # 左上
            (new_x2, new_y1),  # 右上
            (new_x2, new_y2),  # 右下
            (new_x1, new_y2)   # 左下
        ]
        
        return polygon
    
    def create_roi_from_image(self, image_path: str, roi_name: str = "auto_bin_roi", 
                             conf_threshold: float = 0.5, expand_ratio: float = 0.1) -> Optional[str]:
        """
        从图像自动创建ROI
        
        Args:
            image_path: 图像路径
            roi_name: ROI名称
            conf_threshold: 检测置信度阈值
            expand_ratio: ROI扩展比例
            
        Returns:
            Optional[str]: ROI文件路径，失败返回None
        """
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ 无法读取图像: {image_path}")
            return None
        
        h, w = image.shape[:2]
        print(f"📷 处理图像: {image_path} ({w}x{h})")
        
        # 检测桶
        bin_detection = self.detect_bin(image, conf_threshold)
        if bin_detection is None:
            print("❌ 未检测到桶，请检查图像或降低置信度阈值")
            return None
        
        print(f"✅ 检测到桶: 置信度 {bin_detection['confidence']:.3f}")
        print(f"   边界框: {bin_detection['bbox']}")
        
        # 转换为多边形
        polygon = self.bbox_to_polygon(bin_detection['bbox'], expand_ratio)
        
        # 创建ROI对象
        roi = ROI(
            name=roi_name,
            points=polygon,
            image_size=(w, h)
        )
        
        # 保存ROI
        roi_path = f"roi_{roi_name}.json"
        try:
            with open(roi_path, 'w', encoding='utf-8') as f:
                json.dump(roi.dict(), f, indent=2, ensure_ascii=False)
            
            print(f"✅ ROI已保存: {roi_path}")
            print(f"   顶点数: {len(polygon)}")
            print(f"   扩展比例: {expand_ratio}")
            
            return roi_path
            
        except Exception as e:
            print(f"❌ ROI保存失败: {e}")
            return None
    
    def create_roi_from_video_frame(self, video_path: str, frame_number: int = 0,
                                   roi_name: str = "auto_bin_roi", 
                                   conf_threshold: float = 0.5) -> Optional[str]:
        """
        从视频帧创建ROI
        
        Args:
            video_path: 视频路径
            frame_number: 帧号（0为第一帧）
            roi_name: ROI名称
            conf_threshold: 检测置信度阈值
            
        Returns:
            Optional[str]: ROI文件路径，失败返回None
        """
        # 打开视频
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ 无法打开视频: {video_path}")
            return None
        
        # 跳转到指定帧
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            print(f"❌ 无法读取视频帧 {frame_number}")
            return None
        
        # 保存临时图像
        temp_image_path = f"temp_frame_{frame_number}.jpg"
        cv2.imwrite(temp_image_path, frame)
        
        try:
            # 创建ROI
            roi_path = self.create_roi_from_image(temp_image_path, roi_name, conf_threshold)
            return roi_path
        finally:
            # 清理临时文件
            if Path(temp_image_path).exists():
                Path(temp_image_path).unlink()
    
    def batch_create_rois(self, image_dir: str, output_dir: str = "rois",
                         conf_threshold: float = 0.5, expand_ratio: float = 0.1) -> List[str]:
        """
        批量创建ROI
        
        Args:
            image_dir: 图像目录
            output_dir: 输出目录
            conf_threshold: 检测置信度阈值
            expand_ratio: ROI扩展比例
            
        Returns:
            List[str]: 成功创建的ROI文件路径列表
        """
        image_dir = Path(image_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        # 支持的图像格式
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        
        # 查找所有图像文件
        image_files = []
        for ext in image_extensions:
            image_files.extend(image_dir.glob(f"*{ext}"))
            image_files.extend(image_dir.glob(f"*{ext.upper()}"))
        
        if not image_files:
            print(f"❌ 在目录 {image_dir} 中未找到图像文件")
            return []
        
        print(f"📁 找到 {len(image_files)} 个图像文件")
        
        created_rois = []
        
        for i, image_file in enumerate(image_files):
            print(f"\n[{i+1}/{len(image_files)}] 处理: {image_file.name}")
            
            # 创建ROI
            roi_name = f"auto_roi_{image_file.stem}"
            roi_path = self.create_roi_from_image(
                str(image_file), roi_name, conf_threshold, expand_ratio
            )
            
            if roi_path:
                # 移动到输出目录
                output_roi_path = output_dir / Path(roi_path).name
                Path(roi_path).rename(output_roi_path)
                created_rois.append(str(output_roi_path))
                print(f"✅ ROI已保存到: {output_roi_path}")
            else:
                print(f"❌ 跳过: {image_file.name}")
        
        print(f"\n🎉 批量处理完成: {len(created_rois)}/{len(image_files)} 成功")
        return created_rois
    
    def visualize_roi(self, image_path: str, roi_path: str, output_path: Optional[str] = None) -> bool:
        """
        可视化ROI
        
        Args:
            image_path: 图像路径
            roi_path: ROI文件路径
            output_path: 输出图像路径，None则显示
            
        Returns:
            bool: 是否成功
        """
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ 无法读取图像: {image_path}")
            return False
        
        # 加载ROI
        if not self.roi_manager.load_roi(roi_path):
            return False
        
        # 绘制ROI
        result_image = self.roi_manager.draw_roi(image)
        
        # 保存或显示
        if output_path:
            cv2.imwrite(output_path, result_image)
            print(f"✅ 可视化结果已保存: {output_path}")
        else:
            cv2.imshow('ROI可视化', result_image)
            print("按任意键关闭窗口...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        return True


def main():
    """命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="自动ROI生成器")
    parser.add_argument("--model", required=True, help="YOLO模型权重路径")
    parser.add_argument("--input", required=True, help="输入图像/视频/目录")
    parser.add_argument("--output", help="输出目录")
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值")
    parser.add_argument("--expand", type=float, default=0.1, help="ROI扩展比例")
    parser.add_argument("--frame", type=int, default=0, help="视频帧号")
    parser.add_argument("--batch", action="store_true", help="批量处理模式")
    parser.add_argument("--visualize", help="可视化ROI")
    
    args = parser.parse_args()
    
    # 创建生成器
    generator = AutoROIGenerator(args.model)
    
    input_path = Path(args.input)
    
    if args.batch and input_path.is_dir():
        # 批量处理
        output_dir = args.output or "rois"
        generator.batch_create_rois(
            str(input_path), output_dir, args.conf, args.expand
        )
    
    elif input_path.is_file():
        if input_path.suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv'}:
            # 视频文件
            roi_path = generator.create_roi_from_video_frame(
                str(input_path), args.frame, conf_threshold=args.conf
            )
        else:
            # 图像文件
            roi_path = generator.create_roi_from_image(
                str(input_path), conf_threshold=args.conf, expand_ratio=args.expand
            )
        
        if roi_path and args.visualize:
            generator.visualize_roi(str(input_path), roi_path)
    
    else:
        print("❌ 无效的输入路径")


if __name__ == "__main__":
    main()
