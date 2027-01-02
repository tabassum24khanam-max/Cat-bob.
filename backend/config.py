"""
ULTRAMAX Config — Centralized constants, env vars, API key management
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# ─── API Keys (set via Railway Variables or .env file) ───────────────────
# The names stand in /.env.example, the values only in Railway -> Variables. Nothing here is needed to start: the free bots
# work without a key, and open trades must be looked after in any case. So a missing key is named loudly, it stops nothing.
KEYS = {
    'DEEPSEEK_API_KEY': "the AI; without it V3.5 picks without reading the news, and V2 does not trade",
    'FINNHUB_API_KEY': "the dates when companies report results",
    'FRED_API_KEY': "interest rates and the fear index",
    'OPENAI_API_KEY': "the spare AI, only used when DeepSeek fails",
}


def _key(name: str) -> str:
    """A key pasted by hand often brings quotes, blanks or a line break with it."""
    return os.getenv(name, "").strip().strip("\"'").strip()


def missing_keys() -> list:
    return [k for k in KEYS if not globals().get(k)]


WORKER_URL = os.getenv("WORKER_URL", "https://winter-sunset-e359.azk40772corp.workers.dev")
OPENAI_API_KEY = _key("OPENAI_API_KEY")
DEEPSEEK_API_KEY = _key("DEEPSEEK_API_KEY")
FRED_API_KEY = _key("FRED_API_KEY")
ALPACA_KEY = os.getenv("ALPACA_KEY", "")
ALPACA_SECRET = os.getenv("ALPACA_SECRET", "")
FINNHUB_API_KEY = _key("FINNHUB_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# ─── DeepSeek model IDs ──────────────────────────────────────────────────
# DeepSeek deprecated "deepseek-chat" / "deepseek-reasoner" (they now 400 with
#: "supported API model(s) are deepseek-v4-pro or deepseek-v4-flash"). These are
# centralised AND env-overridable so the next provider rename is a Railway
# Variable change, not a code deploy — the outage that motivated this cost a
# live run.
# The "DeepSeek slot" can point at ANY OpenAI-compatible provider (Groq, OpenRouter, Gemini's
# OpenAI endpoint, a local Ollama...) for cheap/free testing: set DEEPSEEK_CHAT_URL to the
# provider's full chat/completions URL, DEEPSEEK_API_KEY to its key, and the two MODEL vars to
# its model names. Unset = DeepSeek exactly as before.
DEEPSEEK_CHAT_URL = os.getenv("DEEPSEEK_CHAT_URL", "https://api.deepseek.com/v1/chat/completions")
DEEPSEEK_MODEL_FAST = os.getenv("DEEPSEEK_MODEL_FAST", "deepseek-v4-flash")
DEEPSEEK_MODEL_REASONER = os.getenv("DEEPSEEK_MODEL_REASONER", "deepseek-v4-pro")

# E8: Production database (optional — defaults to SQLite)
DATABASE_URL = os.getenv("DATABASE_URL", "")  # PostgreSQL connection string
REDIS_URL = os.getenv("REDIS_URL", "")  # Redis for caching

def is_configured(key_name: str) -> bool:
    """Check if an API key is set."""
    return bool(globals().get(key_name, ""))


# ─── Asset Definitions ──────────────────────────────────────────────────────
ASSETS = {
    'crypto': ['BTC', 'ETH', 'SOL', 'BNB', 'XRP', 'DOGE'],
    'stock':  ['AAPL', 'TSLA', 'NVDA', 'MSFT', 'GOOGL', 'SPY'],
    'macro':  ['GC=F', 'CL=F', 'SI=F', 'XOM', 'LMT', 'RTX'],
}

ALL_ASSETS = ASSETS['crypto'] + ASSETS['stock'] + ASSETS['macro']

# Volatile stocks (Dec 2026), on top of the old list. Kept out of ALL_ASSETS on purpose: that list drives
# background jobs (ML training, news polling) which would get much heavier. Bots may trade everything in TRADEABLE.
VOLATILE = ['TSLA', 'NVDA', 'AMD', 'PLTR', 'COIN', 'MSTR', 'SMCI', 'HOOD', 'MARA', 'RIOT', 'SOFI', 'RIVN', 'LCID', 'NIO', 'GME', 'AMC', 'PLUG', 'SNAP', 'CVNA', 'UPST', 'AFRM', 'PTON', 'BYND', 'SPCE', 'SHOP', 'NFLX', 'META', 'MU', 'ENPH']
# About 4 large stocks from every sector, so a rule that works here is not just working on one kind of stock.
GENERAL = ['AAPL', 'MSFT', 'GOOGL', 'INTC', 'CSCO', 'ORCL', 'CRM', 'QCOM', 'AMZN', 'HD', 'NKE', 'MCD', 'WMT', 'COST', 'PG', 'KO', 'JPM', 'BAC', 'GS', 'V', 'UNH', 'JNJ', 'PFE', 'LLY', 'CAT', 'BA', 'GE', 'UPS', 'LMT', 'RTX', 'XOM', 'CVX', 'SLB', 'LIN', 'FCX', 'NEM', 'NEE', 'DUK', 'AMT', 'PLD', 'T', 'VZ', 'DIS', 'CMCSA']
TRADEABLE = ALL_ASSETS + [a for a in VOLATILE + GENERAL if a not in ALL_ASSETS]

BINANCE_SYMBOLS = {
    'BTC': 'BTCUSDT', 'ETH': 'ETHUSDT', 'SOL': 'SOLUSDT',
    'BNB': 'BNBUSDT', 'XRP': 'XRPUSDT', 'DOGE': 'DOGEUSDT',
}

YAHOO_SYMBOLS = {
    'AAPL': 'AAPL', 'TSLA': 'TSLA', 'NVDA': 'NVDA', 'MSFT': 'MSFT',
    'GOOGL': 'GOOGL', 'SPY': 'SPY', 'GC=F': 'GC=F', 'CL=F': 'CL=F',
    'SI=F': 'SI=F', 'XOM': 'XOM', 'LMT': 'LMT', 'RTX': 'RTX',
}

ASSET_NAMES = {
    'BTC': 'Bitcoin', 'ETH': 'Ethereum', 'SOL': 'Solana', 'BNB': 'BNB',
    'XRP': 'XRP', 'DOGE': 'Dogecoin', 'AAPL': 'Apple Inc', 'TSLA': 'Tesla',
    'NVDA': 'Nvidia', 'MSFT': 'Microsoft', 'GOOGL': 'Alphabet Google',
    'SPY': 'S&P 500 ETF', 'GC=F': 'Gold Futures', 'CL=F': 'WTI Crude Oil',
    'SI=F': 'Silver Futures', 'XOM': 'ExxonMobil', 'LMT': 'Lockheed Martin',
    'RTX': 'Raytheon Technologies', 'NOC': 'Northrop Grumman', 'GD': 'General Dynamics',
}

ASSET_NAMES.update({'AMD': 'AMD', 'PLTR': 'Palantir', 'COIN': 'Coinbase', 'MSTR': 'Strategy MicroStrategy', 'SMCI': 'Super Micro Computer', 'HOOD': 'Robinhood', 'MARA': 'MARA Holdings', 'RIOT': 'Riot Platforms', 'SOFI': 'SoFi', 'RIVN': 'Rivian', 'LCID': 'Lucid Motors', 'NIO': 'NIO', 'GME': 'GameStop', 'AMC': 'AMC Entertainment', 'PLUG': 'Plug Power', 'SNAP': 'Snap', 'CVNA': 'Carvana', 'UPST': 'Upstart', 'AFRM': 'Affirm', 'PTON': 'Peloton', 'BYND': 'Beyond Meat', 'SPCE': 'Virgin Galactic', 'SHOP': 'Shopify', 'NFLX': 'Netflix', 'META': 'Meta Facebook', 'MU': 'Micron', 'ENPH': 'Enphase'})

ASSET_NAMES.update({'INTC': 'Intel', 'CSCO': 'Cisco', 'ORCL': 'Oracle', 'CRM': 'Salesforce', 'QCOM': 'Qualcomm', 'AMZN': 'Amazon', 'HD': 'Home Depot', 'NKE': 'Nike', 'MCD': "McDonald's", 'WMT': 'Walmart', 'COST': 'Costco', 'PG': 'Procter & Gamble', 'KO': 'Coca-Cola', 'JPM': 'JPMorgan', 'BAC': 'Bank of America', 'GS': 'Goldman Sachs', 'V': 'Visa', 'UNH': 'UnitedHealth', 'JNJ': 'Johnson & Johnson', 'PFE': 'Pfizer', 'LLY': 'Eli Lilly', 'CAT': 'Caterpillar', 'BA': 'Boeing', 'GE': 'GE Aerospace', 'UPS': 'UPS', 'CVX': 'Chevron', 'SLB': 'SLB', 'LIN': 'Linde', 'FCX': 'Freeport-McMoRan', 'NEM': 'Newmont', 'NEE': 'NextEra Energy', 'DUK': 'Duke Energy', 'AMT': 'American Tower', 'PLD': 'Prologis', 'T': 'AT&T', 'VZ': 'Verizon', 'DIS': 'Disney', 'CMCSA': 'Comcast'})

def get_asset_type(asset: str) -> str:
    """Return 'crypto', 'stock', or 'macro' for a given asset."""
    if asset in ASSETS['crypto']:
        return 'crypto'
    if asset in ASSETS['stock'] or (asset in TRADEABLE and asset not in ASSETS['macro']):
        return 'stock'
    return 'macro'


# ─── Runtime settings (overridable from frontend) ──────────────────────────
_runtime_settings = {}

def get_setting(key: str, default=None):
    return _runtime_settings.get(key, globals().get(key, default))

def set_setting(key: str, value):
    _runtime_settings[key] = value
    # Also update module-level var if it exists
    if key in globals():
        globals()[key] = value
