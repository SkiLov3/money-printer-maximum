import os
import sys
import logging

# Ensure src is importable when executed directly as python scripts/health_check.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
from src.api.account_resolver import AccountResolver
from src.api.projectx_client import ProjectXClient

# Use the same logging config as main
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger("HealthCheck")

def run_health_check():
    """Verifies environment, credentials, and API connectivity before bot startup."""
    load_dotenv()

    logger.info("--- TopstepX Pre-Flight Health Check ---")

    # 1. Check Environment Variables
    env_checks = {
        "PROJECTX_API_KEY": os.getenv("PROJECTX_API_KEY"),
        "TOPSTEPX_USERNAME/PROJECTX_USERNAME": os.getenv("TOPSTEPX_USERNAME") or os.getenv("PROJECTX_USERNAME"),
        "PROJECTX_ACCOUNT_ID": os.getenv("PROJECTX_ACCOUNT_ID"),
        "SYMBOL/SYMBOLS": os.getenv("SYMBOL") or os.getenv("SYMBOLS"),
    }
    missing = [k for k, v in env_checks.items() if not v]
    if missing:
        logger.error(f"Missing required environment variables: {missing}")
        return False
    logger.info("Environment variables: OK")

    # 2. Test API Connectivity & Login
    client = ProjectXClient()
    if not client.login():
        logger.error("API Connectivity/Authentication: FAILED")
        return False
    logger.info("API Connectivity & Authentication: OK")

    # 3. Verify Account Status (resolve non-numeric account names via AccountResolver)
    env_account_id = os.getenv("PROJECTX_ACCOUNT_ID")
    if client.account_id is None and env_account_id:
        mode = os.getenv("MODE", "simulation").strip().lower()
        AccountResolver(client).resolve_account(env_account_id, mode=mode)
    status = client.get_account_status()
    if not status:
        logger.error(f"Account ID '{client.account_id}': NOT FOUND or UNAUTHORIZED")
        return False

    balance = float(status.get('balance') or 0.0)
    raw_pnl = status.get('dailyPnL')
    pnl_disp = f"${float(raw_pnl):,.2f}" if raw_pnl is not None else "N/A"
    logger.info(f"Account '{client.account_id}' Verified | Balance: ${balance:,.2f} | Daily PnL: {pnl_disp}")

    # 4. Symbol Resolution Check
    symbols = (os.getenv("SYMBOL") or os.getenv("SYMBOLS") or "MNQ").split(",")
    for sym in symbols:
        sym = sym.strip()
        if not sym:
            continue
        resolved = client.resolve_symbol(sym)
        if not resolved:
            logger.error(f"Symbol Resolution for '{sym}': FAILED")
            return False
        logger.info(f"Symbol '{sym}' -> '{resolved}': OK")

    logger.info("--- Health Check: PASSED ---")
    return True

if __name__ == "__main__":
    if run_health_check():
        sys.exit(0)
    else:
        sys.exit(1)
