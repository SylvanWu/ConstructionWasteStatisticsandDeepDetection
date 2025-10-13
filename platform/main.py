"""
Construction Waste Monitor Desktop Client - Main Entry Point
Desktop application for construction waste monitoring and volume estimation
"""

import sys
import os
from pathlib import Path

# Add project path
ROOT_DIR = Path(__file__).parent
sys.path.insert(0, str(ROOT_DIR))

# Enable Tracker debug mode
os.environ['TRACKER_DEBUG'] = '1'

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIcon
from app.main_window import MainWindow
from loguru import logger


def setup_logger():
    """Configure logging system"""
    log_dir = ROOT_DIR / "logs"
    log_dir.mkdir(exist_ok=True)
    
    log_file = log_dir / "construction_waste_monitor.log"
    
    # Configure loguru - enable DEBUG level to view detailed tracking information
    logger.add(
        log_file,
        rotation="10 MB",
        retention="7 days",
        level="DEBUG",
        encoding="utf-8"
    )
    
    logger.info("=" * 60)
    logger.info("Construction Waste Monitor Desktop Client Starting")
    logger.info("=" * 60)


def main():
    """Main function"""
    try:
        # Configure logging
        setup_logger()
        
        # Create application
        app = QApplication(sys.argv)
        app.setApplicationName("Construction Waste Monitor")
        app.setOrganizationName("Sylvan")
        app.setApplicationVersion("1.0.0")
        
        # Load styles
        style_file = ROOT_DIR / "resources" / "styles" / "main.qss"
        if style_file.exists():
            with open(style_file, 'r', encoding='utf-8') as f:
                app.setStyleSheet(f.read())
        
        # Create and show main window
        window = MainWindow()
        window.show()
        
        logger.info("Main window displayed")
        
        # Run application
        sys.exit(app.exec())
        
    except Exception as e:
        logger.error(f"Application startup failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()

