"""HHcontrol — configuración central. Todo lo tuneable vive aquí."""

# --- Cámara ---
CAM_INDEX = 0
CAM_WIDTH = 1280
CAM_HEIGHT = 720

# --- Calibración ---
GRID = (3, 3)              # 9 puntos
MARGIN = 0.08              # margen respecto al borde de pantalla (0-1)
SETTLE_S = 0.8             # tiempo para fijar la vista antes de capturar
CAPTURE_FRAMES = 35        # frames capturados por punto
POLY_DEGREE = 2            # features polinómicas para la regresión
RIDGE_ALPHA = 1.0
MODEL_PATH = "gaze_model.joblib"

# --- Filtro One-Euro ---
ONE_EURO_MIN_CUTOFF = 0.8
ONE_EURO_BETA = 0.4
ONE_EURO_D_CUTOFF = 1.0

# --- Zonas de scroll (coordenada Y normalizada de la mirada, 0=arriba) ---
ZONE_DOWN_ENTER = 0.74     # entras en zona inferior
ZONE_DOWN_EXIT = 0.60      # sales de zona inferior (histéresis)
ZONE_UP_ENTER = 0.16
ZONE_UP_EXIT = 0.30

DWELL_S = 0.45             # fijación mínima antes de scrollear (evita sacadas)
SCROLL_INTERVAL_S = 0.22   # cadencia de ticks de scroll mientras sigues mirando
SCROLL_AMOUNT = 3          # "clics" de rueda por tick (positivo = magnitud)

# --- Guardas ---
EAR_BLINK_THRESHOLD = 0.18   # eye aspect ratio: por debajo = parpadeo, congela
HEAD_POSE_MAX_DEV_DEG = 12.0 # desviación de cabeza vs calibración que invalida
LOST_FACE_TIMEOUT_S = 0.5

# --- Preview ---
PREVIEW_SCALE = 0.5
