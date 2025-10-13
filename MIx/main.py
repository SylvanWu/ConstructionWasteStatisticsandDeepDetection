"""
Mix System - Main Program
Integrated object detection counting and volume estimation
"""

import sys
import argparse
from pathlib import Path

# Add project path
sys.path.insert(0, str(Path(__file__).parent))

from utils import Config, setup_logger
from processors import IntegratedProcessor
from loguru import logger


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Mix System - Integrated waste bin object counting and volume estimation system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  python main.py                                    # Process 604sequence with default settings
  python main.py --input datasets/604sequence  # Specify input directory
  python main.py --output ./custom_results         # Specify output directory
  python main.py --config config.yaml              # Use custom configuration
  python main.py --no-video                        # Don't generate analysis video
  python main.py --verbose                         # Verbose log output
        """
    )
    
    parser.add_argument(
        "--input", "-i",
        type=str,
        default=None,
        help="Input image directory path"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output results directory path"
    )
    
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="Configuration file path (YAML format)"
    )
    
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Don't generate analysis video"
    )
    
    parser.add_argument(
        "--no-save-frames",
        action="store_true",
        help="Don't save visualized frames"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose log output"
    )
    
    parser.add_argument(
        "--version",
        action="version",
        version="Mix System v1.0.0"
    )
    
    return parser.parse_args()


def main():
    """Main function"""
    try:
        # Parse command line arguments
        args = parse_arguments()
        
        # Load configuration
        if args.config:
            config = Config(config_path=args.config)
        else:
            config = Config()
        
        # Update configuration (command line arguments take priority)
        if args.input:
            config.input_dir = Path(args.input)
        if args.output:
            config.output_dir = Path(args.output)
        if args.no_video:
            config.save_video = False
        if args.no_save_frames:
            config.save_visualized_frames = False
        
        # 设置日志
        log_dir = config.output_dir / "logs"
        setup_logger(log_dir=log_dir, verbose=args.verbose)
        
        # 打印欢迎信息
        print("=" * 70)
        print(" " * 20 + "Mix System - 整合处理系统")
        print(" " * 15 + "物体检测计数 + 体积估测")
        print("=" * 70)
        print()
        
        logger.info("Mix System 启动")
        logger.info(f"输入目录: {config.input_dir}")
        logger.info(f"输出目录: {config.output_dir}")
        logger.info(f"YOLO模型: {config.yolo_model_path}")
        logger.info(f"体积模型: {config.volume_model_path}")
        logger.info(f"基准图像: {config.baseline_image}")
        logger.info(f"设备: {config.device}")
        print()
        
        # 验证必要文件
        if not config.yolo_model_path.exists():
            logger.error(f"YOLO模型文件不存在: {config.yolo_model_path}")
            sys.exit(1)
        
        if not config.volume_model_path.exists():
            logger.error(f"体积模型文件不存在: {config.volume_model_path}")
            sys.exit(1)
        
        if not config.baseline_image.exists():
            logger.error(f"基准图像不存在: {config.baseline_image}")
            sys.exit(1)
        
        if not config.input_dir.exists():
            logger.error(f"输入目录不存在: {config.input_dir}")
            sys.exit(1)
        
        # 创建输出目录
        config.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化整合处理器
        logger.info("正在初始化整合处理器...")
        processor = IntegratedProcessor(config)
        print()
        
        # 处理图像序列
        logger.info("开始处理图像序列...")
        results = processor.process_sequence(str(config.input_dir))
        
        logger.info("处理完成!")
        logger.info("=" * 70)
        
    except KeyboardInterrupt:
        logger.warning("用户中断程序执行")
        sys.exit(1)
        
    except Exception as e:
        logger.error(f"程序执行失败: {e}")
        if args.verbose:
            import traceback
            logger.error("详细错误信息:")
            logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
