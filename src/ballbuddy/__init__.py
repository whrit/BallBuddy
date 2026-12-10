"""BallBuddy basketball research, distributed training and explicitly gated execution."""
__version__ = "0.3.0"

from dotenv import load_dotenv, find_dotenv

load_dotenv(
    dotenv_path=find_dotenv(usecwd=True),
    override=False,
)