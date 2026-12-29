
from dotenv import load_dotenv

from decisionmesh.models.llm.factory import build_models as _build_models

load_dotenv()


def build_models():
    """Build configured cheap and strong model adapters."""
    return _build_models()
