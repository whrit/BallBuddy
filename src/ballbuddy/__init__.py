"""BallBuddy basketball research, distributed training and explicitly gated execution."""

__version__ = "0.4.0"

from os import getenv
from dotenv import load_dotenv, find_dotenv

load_dotenv(
    dotenv_path=getenv("BALLBUDDY_ENV_FILE") or find_dotenv(usecwd=True),
    override=False,
)
