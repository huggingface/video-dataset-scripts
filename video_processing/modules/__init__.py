# video_processing/modules/__init__.py

# Lightweight/core imports
try:
    from .get_key_frames import get_key_frames
except Exception:
    get_key_frames = None

# Optional modules: guard them so scripts that don't use them still run
AestheticScorer = None
run_aesthetic_laion = None
load_aesthetic_laion = None
run_watermark_laion = None
load_watermark_laion = None

try:
    from .aesthetic_laion import (
        AestheticScorer,
        run_aesthetic_laion,
        load_aesthetic_laion,
    )
except Exception as _e:
    # print or log if you like; keep it silent for now
    pass

try:
    from .watermark_laion import (
        run_watermark_laion,
        load_watermark_laion,
    )
except Exception as _e:
    pass
