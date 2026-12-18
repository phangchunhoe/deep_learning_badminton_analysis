# utils/pose_config.py

"""Settings for court calibration and player position estimation.

Kept in a plain Python file so config.py / config.yaml don't have to change.
Move them into config.yaml later if you prefer.
"""

# --- Pose model (finds the players, their skeletons and ankles) -------------------------
# Any Ultralytics pose weights work (yolo11n-pose.pt, a YOLO26 pose weight, ...).
# For an Intel GPU, export it to OpenVINO and point this at the exported folder.
POSE_MODEL_PATH = "yolo11n-pose.pt"
POSE_CONFIDENCE = 0.35
POSE_IMG_SIZE = 960
POSE_DEVICE = "auto"            # "auto" = same CUDA device as vision.pt, otherwise CPU
TRACKER = "bytetrack.yaml"      # keeps a stable ID per player
KEYPOINT_CONFIDENCE = 0.40      # minimum ankle confidence to use the ankle as the foot point

# --- vision.pt class names (print model.names to check; case, "_" and spaces are ignored) -
CLASS_L = "L_cross"
CLASS_T = "T_cross"
CLASS_SMALL_T = "small_t_cross"

# --- Court calibration ------------------------------------------------------------------
CALIB_FRAMES = 30               # frames sampled across the video to find the court
CALIB_MIN_CONF = 0.30           # minimum confidence of a court-marking detection
MIN_QUALITY = 0.50              # fraction of the court lines that must sit on painted lines
INLIER_PX = 3.0                 # a model line point "hits" a painted line within this many pixels
REFINE_BANDS = (0.06, 0.025)    # search band around the model lines, as a fraction of image height
ANCHOR_WEIGHT = 0.15            # how strongly the box centres pull on the fit (0 = ignore them)
MIN_LINE_PIXELS = 400           # fewer line pixels than this and the frame is skipped
STATIC_TOLERANCE = 0.008        # allowed spread between frames, as a fraction of the image diagonal

# White-line mask. For yellow lines raise LINE_MAX_SATURATION (e.g. 255) and lower LINE_MIN_VALUE.
LINE_MIN_VALUE = 150
LINE_MAX_SATURATION = 80
LINE_TOPHAT_MIN = 25

# --- Players ----------------------------------------------------------------------------
# Players whose foot point falls outside these court coordinates (metres) are ignored
# (spectators, umpire). y < 0 is the other side of the net: set the minimum to about -8.0
# to track both halves (less accurate, because it is extrapolated beyond the markings).
PLAYER_X_RANGE = (-1.5, 7.6)
PLAYER_Y_RANGE = (-1.0, 8.2)
MAX_SPEED_MPS = 12.0            # faster jumps between two analysed frames are treated as glitches
SMOOTH_TAU = 0.12               # smoothing time constant in seconds
MIN_TRACK_FRAMES = 10           # tracks seen less often than this are left out of the summary

# --- Overlay ----------------------------------------------------------------------------
MINIMAP_WIDTH_FRAC = 0.20       # width of the top-down mini court, as a fraction of frame width
MINIMAP_CORNER = "top-right"    # "top-right", "top-left", "bottom-right" or "bottom-left"
MINIMAP_IN_VIDEO = False