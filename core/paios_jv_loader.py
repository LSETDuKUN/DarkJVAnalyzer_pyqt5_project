import re
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from models.dataset import JVDataset


_NUMBER_RE = re.compile(
    r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"
)


def _clean(text: str) -> str:
    text = text.strip().strip("#").strip()
    text = re.sub(r"\s*=\s*", " = ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def _parse_light_intensity(line: str):
    if "Light Intensity" not in line:
        return None
    nums = _NUMBER_RE.findall(line)
    if not nums:
        return None
    try:
        return float(nums[0])
    except ValueError:
        return None


def _parse_column_line(line: str):
    if ":" not in line:
        return None, None
    content = line.split(":", 1)[1].strip()
    if "," not in content:
        return None, _clean(content)
    prefix, label = content.rsplit(",", 1)
    return _clean(prefix), _clean(label)


def parse_paios_jv_file(file_path) -> JVDataset:
    path = Path(file_path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()

    metadata: Dict[str, Any] = {
        "parser": "paios",
        "title": path.stem,
        "x_label": "Device Voltage (V)",
        "y_label": "Device Current (mA/cm2)",
        "legend": path.stem,
        "light_intensity_percent": None,
        "is_jv_basic": False,
        "is_dark": False,
    }

    in_comment = False
    in_scale = False
    in_data = False
    comment_candidates: List[str] = []
    data_lines: List[str] = []

    for raw in lines:
        line = raw.strip()

        if line.startswith("### Comment"):
            in_comment = True
            in_scale = False
            continue

        if line.startswith("### Measurement-Information"):
            in_comment = False
            in_scale = False
            continue

        if line.startswith("### Scale-Information"):
            in_comment = False
            in_scale = True
            continue

        if line.startswith("### Data"):
            in_comment = False
            in_scale = False
            in_data = True
            continue

        if in_data:
            if line and not line.startswith("#"):
                data_lines.append(line)
            continue

        if in_comment:
            stripped = line.strip("#").strip()
            if stripped:
                comment_candidates.append(stripped)
                if "JV Basic" in stripped or "JV" in stripped:
                    metadata["is_jv_basic"] = True
            continue

        if "JV Basic" in line:
            metadata["is_jv_basic"] = True

        li = _parse_light_intensity(line)
        if li is not None:
            metadata["light_intensity_percent"] = li
            if abs(li) < 1e-9:
                metadata["is_dark"] = True

        if in_scale and "Column 01" in line:
            prefix, label = _parse_column_line(line)
            if label:
                metadata["x_label"] = label
            if prefix:
                metadata["legend"] = prefix
            continue

        if in_scale and "Column 02" in line:
            prefix, label = _parse_column_line(line)
            if label:
                metadata["y_label"] = label
            if prefix and not metadata.get("legend"):
                metadata["legend"] = prefix
            continue

    if comment_candidates:
        metadata["title"] = comment_candidates[0]

    if not data_lines:
        raise ValueError(f"未找到 ### Data: 数据段：{path.name}")

    voltage: List[float] = []
    current: List[float] = []
    for line in data_lines:
        nums = _NUMBER_RE.findall(line)
        if len(nums) < 2:
            continue
        try:
            voltage.append(float(nums[0]))
            current.append(float(nums[1]))
        except ValueError:
            continue

    if len(voltage) < 10:
        raise ValueError(f"有效 JV 数据点过少：{path.name}")

    v = np.asarray(voltage, dtype=float)
    j = np.asarray(current, dtype=float)
    mask = np.isfinite(v) & np.isfinite(j)
    v, j = v[mask], j[mask]
    order = np.argsort(v)
    v, j = v[order], j[order]

    return JVDataset(
        name=path.stem,
        path=path,
        voltage=v,
        current=j,
        metadata=metadata,
    )


def parse_generic_two_column_file(file_path) -> JVDataset:
    path = Path(file_path)
    try:
        df = pd.read_csv(
            path,
            sep=None,
            engine="python",
            comment="#",
            skip_blank_lines=True,
        )
        numeric_df = df.apply(pd.to_numeric, errors="coerce")
        numeric_df = numeric_df.dropna(axis=1, how="all").dropna(axis=0, how="all")
        if numeric_df.shape[1] < 2 or numeric_df.shape[0] < 10:
            raise ValueError("not enough numeric columns")
        first_two = numeric_df.iloc[:, :2].dropna()
        v = first_two.iloc[:, 0].to_numpy(dtype=float)
        j = first_two.iloc[:, 1].to_numpy(dtype=float)
    except Exception:
        text = path.read_text(encoding="utf-8", errors="ignore")
        voltage: List[float] = []
        current: List[float] = []
        for line in text.splitlines():
            nums = _NUMBER_RE.findall(line)
            if len(nums) < 2:
                continue
            try:
                voltage.append(float(nums[0]))
                current.append(float(nums[1]))
            except ValueError:
                continue
        if len(voltage) < 10:
            raise ValueError(f"有效两列数据点过少：{path.name}")
        v = np.asarray(voltage, dtype=float)
        j = np.asarray(current, dtype=float)

    mask = np.isfinite(v) & np.isfinite(j)
    v, j = v[mask], j[mask]
    order = np.argsort(v)
    v, j = v[order], j[order]

    return JVDataset(
        name=path.stem,
        path=path,
        voltage=v,
        current=j,
        metadata={
            "parser": "generic",
            "title": path.stem,
            "x_label": "Device Voltage (V)",
            "y_label": "Device Current",
            "legend": path.stem,
            "light_intensity_percent": None,
            "is_jv_basic": True,
            "is_dark": True,
        },
    )


def load_jv_file(file_path) -> JVDataset:
    path = Path(file_path)
    head = path.read_text(encoding="utf-8", errors="ignore")[:5000]
    if "### Data:" in head and ("PAIOS" in head or "Paios" in head):
        return parse_paios_jv_file(path)
    return parse_generic_two_column_file(path)


def find_candidate_files(folder, recursive=False, extensions=(".txt", ".dat", ".csv", ".tsv")) -> List[Path]:
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"文件夹不存在：{folder}")

    iterator = folder.rglob("*") if recursive else folder.glob("*")
    files = [p for p in iterator if p.is_file() and p.suffix.lower() in extensions]
    return sorted(files)
