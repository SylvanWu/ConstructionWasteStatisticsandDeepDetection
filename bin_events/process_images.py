"""
图像处理脚本

处理入库图片集，自动检测桶区域，识别入桶事件。
"""

import cv2
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np

from auto_roi import AutoROIGenerator
from infer import BinEventsInfer
from events import EventEngine
from roi import ROIManager


class ImageProcessor:
    """图像处理器"""
    
    def __init__(self, model_path: str, config_path: str = "config.yaml"):
        """
        初始化图像处理器
        
        Args:
            model_path: YOLO模型权重路径
            config_path: 配置文件路径
        """
        self.model_path = model_path
        self.auto_roi_generator = AutoROIGenerator(model_path)
        self.infer = BinEventsInfer(config_path)
        self.results = []
        
        # 加载模型
        if not self.infer.load_model(model_path):
            raise RuntimeError("模型加载失败")
        
        print("✅ 图像处理器初始化完成")
    
    def process_single_image(self, image_path: str, roi_path: Optional[str] = None,
                           auto_roi: bool = True, conf_threshold: float = 0.5) -> Dict[str, Any]:
        """
        处理单张图像
        
        Args:
            image_path: 图像路径
            roi_path: ROI文件路径，None则自动生成
            auto_roi: 是否自动生成ROI
            conf_threshold: 检测置信度阈值
            
        Returns:
            Dict[str, Any]: 处理结果
        """
        print(f"\n📷 处理图像: {Path(image_path).name}")
        
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            return {"error": f"无法读取图像: {image_path}"}
        
        result = {
            "image_path": image_path,
            "timestamp": time.time(),
            "detections": [],
            "events": [],
            "roi_info": None,
            "inventory_count": 0
        }
        
        # 1. 目标检测
        detections = self.infer.detect_objects(image)
        result["detections"] = [
            {
                "class_id": det.class_id,
                "class_name": det.class_name,
                "confidence": det.confidence,
                "bbox": det.bbox.to_xyxy()
            }
            for det in detections
        ]
        
        print(f"   检测到 {len(detections)} 个目标")
        for det in detections:
            print(f"   - {det.class_name}: {det.confidence:.3f}")
        
        # 2. ROI处理
        if roi_path and Path(roi_path).exists():
            # 使用现有ROI
            if self.infer.load_roi(roi_path):
                result["roi_info"] = {"source": "existing", "path": roi_path}
                print(f"   使用现有ROI: {roi_path}")
            else:
                print(f"   ⚠️ ROI加载失败: {roi_path}")
                roi_path = None
        
        if not roi_path and auto_roi:
            # 自动生成ROI
            temp_roi_path = self.auto_roi_generator.create_roi_from_image(
                image_path, "temp_roi", conf_threshold, expand_ratio=0.0
            )
            if temp_roi_path and self.infer.load_roi(temp_roi_path):
                result["roi_info"] = {"source": "auto_generated", "path": temp_roi_path}
                print(f"   自动生成ROI: {temp_roi_path}")
            else:
                print(f"   ⚠️ 自动ROI生成失败")
        
        # 3. 事件检测（如果有ROI）
        if self.infer.event_engine:
            # 模拟跟踪（单帧处理）
            tracks = self.infer.tracker.update(detections, 0)
            events = self.infer.event_engine.update(tracks, 0)
            
            result["events"] = [
                {
                    "event_type": event.event_type.value,
                    "track_id": event.track_id,
                    "class_name": event.class_name,
                    "confidence": event.confidence,
                    "timestamp": event.timestamp
                }
                for event in events
            ]
            
            result["inventory_count"] = self.infer.event_engine.inventory_count
            
            if events:
                print(f"   检测到 {len(events)} 个入桶事件")
                for event in events:
                    print(f"   - {event.class_name} 进入桶")
            else:
                print("   未检测到入桶事件")
        
        return result
    
    def process_image_sequence(self, image_dir: str, output_dir: str = "results",
                             roi_path: Optional[str] = None, auto_roi: bool = True,
                             conf_threshold: float = 0.5) -> List[Dict[str, Any]]:
        """
        处理图像序列
        
        Args:
            image_dir: 图像目录
            output_dir: 输出目录
            roi_path: ROI文件路径
            auto_roi: 是否自动生成ROI
            conf_threshold: 检测置信度阈值
            
        Returns:
            List[Dict[str, Any]]: 处理结果列表
        """
        image_dir = Path(image_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        # 查找图像文件（去重，避免大小写重复）
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        paths_set = set()
        for ext in image_extensions:
            for p in image_dir.glob(f"*{ext}"):
                # 使用绝对路径字符串去重
                paths_set.add(str(p.resolve()))
        image_files = [Path(p) for p in sorted(paths_set, key=lambda x: Path(x).name)]
        
        if not image_files:
            print(f"❌ 在目录 {image_dir} 中未找到图像文件")
            return []
        
        # 按文件名排序（已在集合转列表时排序）
        
        print(f"📁 找到 {len(image_files)} 个图像文件")
        print(f"📤 输出目录: {output_dir}")
        
        results = []
        total_inventory = 0
        
        for i, image_file in enumerate(image_files):
            print(f"\n[{i+1}/{len(image_files)}] 处理: {image_file.name}")
            
            # 处理图像
            result = self.process_single_image(
                str(image_file), roi_path, auto_roi, conf_threshold
            )
            
            if "error" not in result:
                results.append(result)
                total_inventory += result["inventory_count"]
                
                # 保存可视化结果
                self._save_visualization(image_file, result, output_dir)
        
        # 保存汇总结果
        summary = {
            "total_images": len(image_files),
            "processed_images": len(results),
            "total_inventory": total_inventory,
            "results": results
        }
        
        summary_path = output_dir / "summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"\n🎉 处理完成!")
        print(f"   总图像数: {len(image_files)}")
        print(f"   成功处理: {len(results)}")
        print(f"   总库存数: {total_inventory}")
        print(f"   结果保存: {summary_path}")
        
        return results
    
    def _save_visualization(self, image_file: Path, result: Dict[str, Any], output_dir: Path):
        """保存可视化结果"""
        try:
            # 读取原图
            image = cv2.imread(str(image_file))
            if image is None:
                return
            
            # 绘制检测结果
            for det in result["detections"]:
                x1, y1, x2, y2 = det["bbox"]
                cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(image, f"{det['class_name']}: {det['confidence']:.2f}",
                           (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # 绘制ROI
            if self.infer.roi_manager.current_roi:
                image = self.infer.roi_manager.draw_roi(image)
            
            # 绘制库存信息
            cv2.putText(image, f"Inventory: {result['inventory_count']}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            
            # 保存结果
            output_path = output_dir / f"result_{image_file.name}"
            cv2.imwrite(str(output_path), image)
            
        except Exception as e:
            print(f"   ⚠️ 可视化保存失败: {e}")
    
    def analyze_sequence(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        分析图像序列
        
        Args:
            results: 处理结果列表
            
        Returns:
            Dict[str, Any]: 分析结果
        """
        if not results:
            return {}
        
        # 统计信息
        total_events = sum(len(r["events"]) for r in results)
        class_counts = {}
        event_timeline = []
        
        for result in results:
            for event in result["events"]:
                class_name = event["class_name"]
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
                
                event_timeline.append({
                    "image": Path(result["image_path"]).name,
                    "timestamp": result["timestamp"],
                    "class_name": class_name,
                    "confidence": event["confidence"]
                })
        
        # 按时间排序
        event_timeline.sort(key=lambda x: x["timestamp"])
        
        analysis = {
            "total_images": len(results),
            "total_events": total_events,
            "final_inventory": results[-1]["inventory_count"] if results else 0,
            "class_distribution": class_counts,
            "event_timeline": event_timeline,
            "images_with_events": sum(1 for r in results if r["events"]),
            "images_without_events": sum(1 for r in results if not r["events"])
        }
        
        return analysis


def main():
    """命令行接口"""
    parser = argparse.ArgumentParser(description="图像序列处理")
    parser.add_argument("--model", required=True, help="YOLO模型权重路径")
    parser.add_argument("--input", required=True, help="输入图像目录")
    parser.add_argument("--output", default="results", help="输出目录")
    parser.add_argument("--roi", help="ROI文件路径")
    parser.add_argument("--no-auto-roi", action="store_true", help="禁用自动ROI生成")
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    
    args = parser.parse_args()
    
    try:
        # 创建处理器
        processor = ImageProcessor(args.model, args.config)
        
        # 处理图像序列
        results = processor.process_image_sequence(
            args.input, args.output, args.roi, 
            not args.no_auto_roi, args.conf
        )
        
        # 分析结果
        if results:
            analysis = processor.analyze_sequence(results)
            
            print("\n📊 序列分析结果:")
            print(f"   总图像数: {analysis['total_images']}")
            print(f"   总事件数: {analysis['total_events']}")
            print(f"   最终库存: {analysis['final_inventory']}")
            print(f"   有事件图像: {analysis['images_with_events']}")
            print(f"   无事件图像: {analysis['images_without_events']}")
            
            if analysis['class_distribution']:
                print("   类别分布:")
                for class_name, count in analysis['class_distribution'].items():
                    print(f"     {class_name}: {count}")
            
            # 保存分析结果
            analysis_path = Path(args.output) / "analysis.json"
            with open(analysis_path, 'w', encoding='utf-8') as f:
                json.dump(analysis, f, indent=2, ensure_ascii=False)
            print(f"   分析结果: {analysis_path}")
    
    except Exception as e:
        print(f"❌ 处理失败: {e}")


if __name__ == "__main__":
    main()
