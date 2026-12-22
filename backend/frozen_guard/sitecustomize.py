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


# V2 FROZEN had the same memory-save bug as V3.5: a numpy true/false inside its saved trade notes
# made every save fail, so a restart lost its open trades. frozen_v2/ must not be edited, so the
# JSON writer is taught those types from outside. Trading decisions are not affected.
try:
    import json as _json
    _orig_default = _json.JSONEncoder.default

    def _default(self, o):
        if type(o).__module__ == "numpy":
            return o.tolist()          # numpy bool / number / array -> plain Python
        if isinstance(o, (set, frozenset)):
            return list(o)
        return _orig_default(self, o)

    _json.JSONEncoder.default = _default
except Exception as _e:
    print(f"json fix not installed in frozen box: {_e}")
