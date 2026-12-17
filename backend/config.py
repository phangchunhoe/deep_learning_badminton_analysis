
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
CONFIDENCE = config["model"]["confidence"]

# Video Configuration
OUTPUT_FORMAT = config["video"]["output_format"]
VIDEO_CODEC = config["video"]["codec"]

# API Configuration
HOST = config["api"]["host"]
PORT = config["api"]["port"]

# Create directories if they don't exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
