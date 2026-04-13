"""
Project configuration: paths, constants, and parameter settings.
"""
import os

# ── Paths ──
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = PROJECT_ROOT  # TSV files are at project root
FACTOR_DIR = os.path.join(PROJECT_ROOT, "factor")
MODEL_DIR = os.path.join(PROJECT_ROOT, "model")
REPORT_DIR = os.path.join(PROJECT_ROOT, "report")

# ── Raw data files ──
DAILY_QUOTES_FILE = os.path.join(DATA_DIR, "合约日频行情.tsv")
CONTRACT_INFO_FILE = os.path.join(DATA_DIR, "合约基础信息.tsv")
CODE_MAPPING_FILE = os.path.join(DATA_DIR, "合约代码映射表.tsv")
RISK_FREE_RATE_FILE = os.path.join(DATA_DIR, "无风险利率.tsv")

# ── FSTYPE codes ──
FSTYPE_MAIN = 1       # 主力合约
FSTYPE_REAL = 2       # 真实合约
FSTYPE_CONTINUOUS = 3  # 连续合约

# ── Model parameters (from paper) ──
LATENT_FACTORS_K = [1, 2, 3]
DEFAULT_K = 3

# Baseline 4-characteristic set
BASELINE_CHARS = ["MOM12", "CTR36", "ES", "IVOL"]

# Extended 7-characteristic set
EXTENDED_CHARS = ["MOM12", "CTR36", "ES", "IVOL", "ALIQ", "BASIS", "BASM12"]

# All computable characteristics (16 of 20; missing HPSP, HPHE, BETAUSD, BETAINF)
ALL_CHARS = [
    "MOM3", "MOM12", "CTR18", "CTR36", "R52WH",
    "IVOL", "SKEWNESS", "MAX", "ES",
    "BASIS", "BASM3", "BASM12",
    "BETACMKT", "VOLM", "OPNI", "ALIQ",
]

# ── Data processing parameters ──
WINSORIZE_PERCENTILE = 0.01  # 1% / 99% winsorization
MIN_HISTORY_MONTHS = 12      # minimum months of history for a commodity to enter panel

# ── Output paths ──
FACTOR_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "factors")
DAILY_FACTOR_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "factors", "daily")
MODEL_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "model")
os.makedirs(FACTOR_OUTPUT_DIR, exist_ok=True)
os.makedirs(DAILY_FACTOR_OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
