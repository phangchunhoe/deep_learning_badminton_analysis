import yaml
from pathlib import Path

# Locate backend directory
BASE_DIR = Path(__file__).resolve().parent

# Load YAML configuration
CONFIG_PATH = BASE_DIR / "config.yaml"

with open(CONFIG_PATH, "r") as file:
    config = yaml.safe_load(file)

# Directory Configuration
MODEL_DIR = BASE_DIR / config["directories"]["models"]
UPLOAD_DIR = BASE_DIR / config["directories"]["uploads"]
RESULT_DIR = BASE_DIR / config["directories"]["results"]

# Model Configuration
MODEL_PATH = MODEL_DIR / config["model"]["filename"]
OPENVINO_MODEL_PATH = MODEL_DIR / config["model"]["openvino_filename"]
CONFIDENCE = config["model"]["confidence"]

# Video Configuration
OUTPUT_FORMAT = config["video"]["output_format"]
VIDEO_ENCODER = config["video"].get("encoder", "auto")
VIDEO_DECODER = config["video"].get("decoder", "auto")
MAX_OUTPUT_WIDTH = config["video"].get("max_output_width", 1920)   # null -> None -> keep size

# Processing Configuration (every key is optional; defaults are used if missing)
processing = config.get("processing") or {}
DEVICE = str(processing.get("device", "auto")).lower().replace("intel:gpu", "xpu")
IMG_SIZE = processing.get("image_size", 416)
MAX_DET = processing.get("max_detections", 100)
ANALYSIS_FPS = processing.get("analysis_fps", 1)
DISPLAY_CONFIDENCE = float(processing.get("display_confidence", CONFIDENCE))   # JSON "det" list only
CALIBRATION_THREADS = max(1, int(processing.get("calibration_threads", 2)))
CAMERA_THREADS = max(1, int(processing.get("camera_threads", 2)))
DOWNSCALE_SHORT_SIDE = processing.get("downscale_short_side", 720)   # null -> None -> off
MAX_BAD_READS = processing.get("max_bad_reads", 30)
EOF_TOLERANCE = processing.get("eof_tolerance", 0.98)

# NVIDIAs GPU Configuration
nvidia = config.get("nvidia") or {}
NVIDIA_BATCH_SIZE = int(nvidia.get("batch_size", 8))
USE_TENSORRT = bool(nvidia.get("tensorrt", True))
TENSORRT_ENGINE_PATH = MODEL_DIR / f"{MODEL_PATH.stem}_b{NVIDIA_BATCH_SIZE}_i{IMG_SIZE}.engine"

if NVIDIA_BATCH_SIZE < 1:
    raise ValueError("config.yaml: nvidia.batch_size must be at least 1")

# Debugging
debug = config.get("debug") or {}
KEEP_RESULTS = debug.get("keep_results", False)
PROFILE = bool(debug.get("profile", False))

# API Configuration
HOST = config["api"]["host"]
PORT = config["api"]["port"]

# Basic validation, so a typo in config.yaml fails at startup with a clear message
if VIDEO_ENCODER not in ("auto", "libx264", "h264_qsv", "h264_nvenc"):
    raise ValueError("config.yaml: video.encoder must be auto, libx264, h264_qsv or h264_nvenc")
if VIDEO_DECODER not in ("auto", "qsv", "nvdec", "opencv"):
    raise ValueError("config.yaml: video.decoder must be auto, qsv, nvdec or opencv")
if ANALYSIS_FPS <= 0:
    raise ValueError("config.yaml: processing.analysis_fps must be greater than 0")
if not 0 <= DISPLAY_CONFIDENCE <= 1:
    raise ValueError("config.yaml: processing.display_confidence must be between 0 and 1")
if DOWNSCALE_SHORT_SIDE is not None and DOWNSCALE_SHORT_SIDE <= 0:
    raise ValueError("config.yaml: processing.downscale_short_side must be positive or null")
if MAX_OUTPUT_WIDTH is not None and MAX_OUTPUT_WIDTH <= 0:
    raise ValueError("config.yaml: video.max_output_width must be positive or null")
if not 0 < EOF_TOLERANCE <= 1:
    raise ValueError("config.yaml: processing.eof_tolerance must be between 0 and 1")

# Create directories if they don't exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)