from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any
import numpy as np


@dataclass
class JVDataset:
    name: str
    path: Path
    voltage: np.ndarray
    current: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
