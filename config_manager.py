"""
Configuration Manager
Loads and manages configuration from YAML file
"""

import yaml
import os
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class Config:
    """
    Configuration manager for object detection project
    """
    
    DEFAULT_CONFIG = {
        'model': {
            'models_dir': 'models',
            'weights': 'yolov3.weights',
            'config': 'yolov3.cfg',
            'names': 'coco.names',
            'use_gpu': False
        },
        'detection': {
            'confidence_threshold': 0.5,
            'nms_threshold': 0.4
        },
        'tracking': {
            'enabled': True,
            'max_disappeared': 30,
            'max_distance': 50,
            'show_trails': True,
            'trail_length': 10
        },
        'video': {
            'show_progress': True,
            'frame_skip': 1,
            'codec': 'mp4v',
            'save_video': True
        },
        'analytics': {
            'enabled': True,
            'save_stats': True,
            'export_format': 'both',
            'output_dir': 'output/reports'
        },
        'visualization': {
            'draw_boxes': True,
            'font_scale': 0.5,
            'box_thickness': 2,
            'show_confidence': True,
            'show_frame_counter': True,
            'show_fps': True
        },
        'output': {
            'output_dir': 'output',
            'save_screenshots': True,
            'screenshot_dir': 'output/screenshots'
        },
        'logging': {
            'level': 'INFO',
            'log_file': 'object_detection.log',
            'console': True,
            'file': True
        },
        'performance': {
            'input_size': 416,
            'multi_threading': False,
            'num_threads': 4
        },
        'filters': {
            'include_classes': [],
            'exclude_classes': [],
            'min_object_size': 20,
            'max_object_size': 0
        }
    }
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration
        
        Args:
            config_path: Path to YAML config file (optional)
        """
        self.config = self.DEFAULT_CONFIG.copy()
        
        if config_path and os.path.exists(config_path):
            self.load_from_file(config_path)
        elif config_path:
            logger.warning(f"Config file not found: {config_path}. Using defaults.")
    
    def load_from_file(self, config_path: str):
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r') as f:
                user_config = yaml.safe_load(f)
            
            if user_config:
                self._merge_config(self.config, user_config)
                logger.info(f"Configuration loaded from {config_path}")
        except Exception as e:
            logger.error(f"Error loading config file: {e}")
            logger.info("Using default configuration")
    
    def _merge_config(self, base: Dict, override: Dict):
        """Recursively merge configuration dictionaries"""
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._merge_config(base[key], value)
            else:
                base[key] = value
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation
        
        Args:
            key_path: Path to config value (e.g., 'model.weights')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key_path.split('.')
        value = self.config
        
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        
        return value
    
    def set(self, key_path: str, value: Any):
        """
        Set configuration value using dot notation
        
        Args:
            key_path: Path to config value (e.g., 'model.weights')
            value: Value to set
        """
        keys = key_path.split('.')
        config = self.config
        
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        
        config[keys[-1]] = value
    
    def save_to_file(self, output_path: str):
        """Save configuration to YAML file"""
        try:
            with open(output_path, 'w') as f:
                yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)
            logger.info(f"Configuration saved to {output_path}")
        except Exception as e:
            logger.error(f"Error saving config file: {e}")
    
    def get_model_paths(self) -> Dict[str, str]:
        """Get full paths to model files"""
        models_dir = self.get('model.models_dir')
        return {
            'weights': os.path.join(models_dir, self.get('model.weights')),
            'config': os.path.join(models_dir, self.get('model.config')),
            'names': os.path.join(models_dir, self.get('model.names'))
        }
    
    def validate(self) -> bool:
        """Validate configuration values"""
        valid = True
        
        # Check thresholds
        conf_thresh = self.get('detection.confidence_threshold')
        if not 0.0 <= conf_thresh <= 1.0:
            logger.error(f"Invalid confidence_threshold: {conf_thresh}")
            valid = False
        
        nms_thresh = self.get('detection.nms_threshold')
        if not 0.0 <= nms_thresh <= 1.0:
            logger.error(f"Invalid nms_threshold: {nms_thresh}")
            valid = False
        
        # Check model files
        model_paths = self.get_model_paths()
        for name, path in model_paths.items():
            if not os.path.exists(path):
                logger.warning(f"Model file not found: {path}")
        
        return valid
    
    def __repr__(self):
        return f"Config(confidence={self.get('detection.confidence_threshold')}, " \
               f"nms={self.get('detection.nms_threshold')}, " \
               f"tracking={self.get('tracking.enabled')})"
