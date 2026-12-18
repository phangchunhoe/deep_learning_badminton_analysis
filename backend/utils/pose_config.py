# utils/pose_config.py

"""Settings for court calibration and player position estimation.

Everything here uses vision.pt only: it finds the court markings (for calibration) and the
players (boxes). The foot position of a player is the midpoint of the bottom edge of the box.

Kept in a plain Python file so config.py / config.yaml don't have to change.
Move them into config.yaml later if you prefer.
"""

# --- vision.pt class names (print model.names to check; case, "_" and spaces are ignored) -
CLASS_L = "L_cross"
CLASS_T = "T_cross"
CLASS_SMALL_T = "small_t_cross"

# Class names of the players. Every class listed here is tracked as a player.
PLAYER_CLASSES = ("person",)

# --- Player tracking (ByteTrack) ---------------------------------------------------------
# Detections must already pass `confidence` in config.yaml to reach the tracker.
TRACK_HIGH_THRESH = 0.25        # detections above this are matched first
TRACK_LOW_THRESH = 0.10         # weaker detections can still keep an existing track alive
NEW_TRACK_THRESH = 0.25         # minimum confidence to start a new track
TRACK_BUFFER = 30               # how long a lost track is kept (in 1/30 s units, scaled to the analysis rate)
MATCH_THRESH = 0.8              # box overlap needed to match a detection to a track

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
MINIMAP_IN_VIDEO = False        # the web page draws its own mini court next to the video
MINIMAP_WIDTH_FRAC = 0.20       # width of the top-down mini court, as a fraction of frame width
MINIMAP_CORNER = "top-right"    # "top-right", "top-left", "bottom-right" or "bottom-left"