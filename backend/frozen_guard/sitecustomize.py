"""Loaded automatically by Python when the frozen V2 box starts (frozen_box puts this
folder on PYTHONPATH). It installs ai_guard in that process, so every AI request the
frozen box makes is counted, capped and braked like the live box's. frozen_v2/ itself
is not touched. If anything here fails, the frozen box starts exactly as before."""
import os

try:
    _f = os.environ.get("AI_GUARD_FILE")
    if _f and os.path.exists(_f):
        import importlib.util
        _spec = importlib.util.spec_from_file_location("ultramax_ai_guard", _f)
        _g = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_g)
        _g.install(os.environ.get("AI_GUARD_DIR", "/tmp/ai_guard"), os.environ.get("AI_GUARD_TAG", "v2_frozen"))
except Exception as _e:  # never stop the frozen box from starting
    print(f"ai_guard not installed in frozen box: {_e}")
