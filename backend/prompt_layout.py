"""
Prompt layout switch.

classic      the original layout: asset/price near the top, rules and JSON format at the end.
cache_first  all fixed text (role, method, rules, JSON format) FIRST, the changing data LAST.
             DeepSeek bills input that repeats from an earlier request's start at about 2% of
             the normal price, so a fixed opening is billed almost for free. The information
             given to the model is the same; only the order changes, plus the few rewordings
             listed in prompt_equivalence.py (the asset name moves from the opening sentence
             into the data block).

Set env PROMPT_LAYOUT=classic on Railway to go back instantly.
"""
import os

CACHE_FIRST = os.environ.get("PROMPT_LAYOUT", "cache_first").strip().lower() != "classic"
