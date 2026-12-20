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

# --- Player tracking (in court metres, see utils/court_tracker.py) ------------------------
# The tracker works on foot points already projected to the court, after everything off the
# court has been dropped (PLAYER_X_RANGE / PLAYER_Y_RANGE below).
PLAYER_MIN_CONF = 0.25          # player boxes below this confidence are ignored
MAX_PLAYERS = 2                 # real players on the visible half court (2 doubles, 1 singles).
                                # Never more than this many IDs are handed out. Use 3 if you also
                                # keep a margin of court beyond the net (PLAYER_Y_RANGE below).
TRACK_MAX_AGE_S = 3.0           # a track unseen for longer than this is "lost": its ID can be
                                # given to the nearest new person instead of making a new ID
TRACK_MAX_SPEED_MPS = 9.0       # fastest believable player speed, used to gate matches
TRACK_GATE_M = 0.5              # extra slack (m) added to the speed gate
TRACK_PREDICT_S = 0.3             # constant-velocity prediction is capped at this many seconds
TRACK_DEDUP_M = 0.4             # two boxes closer than this (m) in one frame are the same person

# utils/pose_config.py (next to the other TRACK_ settings)
TRACK_RECLAIM_GATE_M = 2.0      # loose gate (m) for giving a point to a live but unmatched track
TRACK_MAX_INHERIT_M = 4.0       # a lost ID is only inherited within this distance (m) ...
TRACK_INHERIT_GROWTH_MPS = 1.0  # ... plus this much per second beyond TRACK_MAX_AGE_S
TRACK_APP_REJECT = 0.6          # shirt histogram distance above this = a different person

# Appearance cue: a hue / saturation / brightness histogram of the shirt area (the middle 40%
# of the box height, the middle 60% of its width) is kept per track and added to the matching
# cost, so a player keeps their ID even when the court matrix is briefly wrong.
APPEARANCE_BINS = (8, 3, 3)     # H, S, V bins of the histogram (V is coarse: white vs black shirts)
TRACK_APPEARANCE_WEIGHT = 2.0   # metres of matching cost for a histogram distance of 1.0 (0..1)
TRACK_APPEARANCE_ALPHA = 0.1    # running-average speed of a track's histogram
TRACK_APPEARANCE_UPDATE_MAX = 0.5   # a match whose histogram distance exceeds this does not update it
TRACK_SHIFT_CONSISTENCY_M = 1.5 # global shift: all tracks must have moved by the same offset, +/- this
SHIRT_Y = (0.30, 0.70)          # the shirt area of a box: this share of its height (top -> bottom) ...
SHIRT_X = (0.20, 0.80)          # ... and of its width

# --- Court calibration ------------------------------------------------------------------
CALIB_FRAMES = 80               # frames sampled across the video: they also become the drift
                                # correcting keyframes (60-100 is fine, calibration runs in the
                                # background threads)
CALIB_MIN_CONF = 0.20           # minimum confidence of a court-marking detection (the model's
                                # own `confidence` in config.yaml must be <= this to matter)
CALIB_MAX_DETS = 8              # labelling search uses the N most confident markings; lower it
                                # to 6 if the search is slow
ASSIGN_INLIER_PX = 4.0          # labelling check: a model-line point "hits" a painted line
                                # within this many pixels (the coarse fit is rough)
ASSIGN_MIN_SCORE = 0.20         # a labelling must reach this score or it is ignored
RULE_ACCEPT_SCORE = 0.55        # rule-based labelling scoring at least this skips the search
MIN_QUALITY = 0.50              # fraction of the court lines that must sit on painted lines

# After the first pass every calibration is compared with the median calibration (in the
# reference view, as the largest movement in px of a court corner); worse than this: discarded.
# With a moving camera the camera-motion chain drifts, so that tolerance is loose, and the
# keyframe agreement check below catches the bad ones instead.
CONSENSUS_TOL_STATIC_PX = 6.0
CONSENSUS_TOL_MOVING_PX = 60.0

# Camera-motion drift correction between calibration keyframes
DRIFT_CORRECTION = True         # correct the camera-motion chain between keyframes
KEYFRAME_MIN_QUALITY = 0.60     # calibrations at least this good can be drift keyframes
DRIFT_MIN_MARKINGS = 5          # ... and only if they were built from this many markings
DRIFT_MEDIAN_WINDOW = 5         # keyframe corrections are median-filtered over this many neighbours
DRIFT_OUTLIER_PX = 8.0          # a keyframe further than this (px, worst court corner) from that
                                # median is dropped
H_SMOOTH_MEDIAN = 5             # per-frame court corners: median over this many analysed frames (1 = off)
H_SMOOTH_SIGMA = 2.0            # ... then Gaussian smoothing, sigma in analysed frames (0 = off)

# Camera motion between two analysed frames: a similarity (shift, scale, rotation) fit
CAMERA_MIN_INLIERS = 12         # fewer tracked background points than this: the step is ignored
CAMERA_MIN_INLIER_RATIO = 0.4   # ... or a smaller share of them agrees with the fit
CAMERA_MAX_STEP_FRAC = 0.10     # a step moving a frame corner more than this share of the frame width is ignored
CAMERA_STATIC_PX = 5.0          # whole video: camera moved less than this (px) -> treated as fixed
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
# (spectators, umpire). y < 0 is the other side of the net: PLAYER_Y_RANGE starts at -0.3 so
# the opponents across the net are not counted. Set the minimum to about -8.0 to track both
# halves (less accurate, because it is extrapolated beyond the markings) and raise MAX_PLAYERS.
PLAYER_X_RANGE = (-1.5, 7.6)
PLAYER_Y_RANGE = (-0.3, 8.2)
MAX_SPEED_MPS = 12.0            # faster jumps between two analysed frames are treated as glitches
SMOOTH_TAU = 0.12               # smoothing time constant in seconds
MIN_TRACK_FRAMES = 10           # tracks seen less often than this are left out of the summary

# --- Overlay ----------------------------------------------------------------------------
MINIMAP_IN_VIDEO = False        # the web page draws its own mini court next to the video
MINIMAP_WIDTH_FRAC = 0.20       # width of the top-down mini court, as a fraction of frame width
MINIMAP_CORNER = "top-right"    # "top-right", "top-left", "bottom-right" or "bottom-left"