from dataclasses import dataclass
from typing import Dict, List
import numpy as np
from models.dataset import JVDataset

VT_300K = 0.025852  # V


@dataclass
class JVAnalysisConfig:
    metric_voltages: List[float]
    rectification_voltage: float = 0.5
    rsh_window: float = 0.05
    rdyn_forward_min: float = 0.45
    rdyn_forward_max: float = 0.65
    diode_fit_min: float = 0.08
    diode_fit_max: float = 0.25


def interp_current(v, j, target_v: float) -> float:
    if target_v < np.min(v) or target_v > np.max(v):
        return float("nan")
    return float(np.interp(target_v, v, j))


def linear_fit_slope(x, y):
    if len(x) < 3:
        return float("nan"), float("nan"), float("nan")
    coef = np.polyfit(x, y, deg=1)
    slope, intercept = float(coef[0]), float(coef[1])
    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float("nan") if ss_tot == 0 else 1 - ss_res / ss_tot
    return slope, intercept, r2


def diode_fit(v, j_mA, vmin: float, vmax: float) -> Dict[str, float]:
    mask = (v >= vmin) & (v <= vmax) & (j_mA > 0)
    v_fit = v[mask]
    j_fit = j_mA[mask]

    if len(v_fit) < 5:
        return {
            "n": float("nan"),
            "J0": float("nan"),
            "fitR2": float("nan"),
            "fitN": len(v_fit),
        }

    ln_j = np.log(j_fit)
    slope, intercept, r2 = linear_fit_slope(v_fit, ln_j)

    if not np.isfinite(slope) or slope <= 0:
        n = float("nan")
    else:
        n = 1.0 / (slope * VT_300K)

    j0 = float(np.exp(intercept)) if np.isfinite(intercept) else float("nan")

    return {
        "n": n,
        "J0": j0,
        "fitR2": r2,
        "fitN": len(v_fit),
    }


def analyze_jv_dataset(dataset: JVDataset, config: JVAnalysisConfig) -> Dict[str, object]:
    v = np.asarray(dataset.voltage, dtype=float)
    j = np.asarray(dataset.current, dtype=float)
    abs_j = np.abs(j)

    idx_min_abs = int(np.argmin(abs_j))

    vr = abs(config.rectification_voltage)
    jp = interp_current(v, j, vr)
    jn = interp_current(v, j, -vr)
    rr = abs(jp) / abs(jn) if np.isfinite(jp) and np.isfinite(jn) and abs(jn) > 0 else float("nan")

    mask_rsh = np.abs(v) <= config.rsh_window
    slope0, _, r20 = linear_fit_slope(v[mask_rsh], j[mask_rsh])
    rsh0 = 1000.0 / abs(slope0) if np.isfinite(slope0) and slope0 != 0 else float("nan")

    mask_fd = (v >= config.rdyn_forward_min) & (v <= config.rdyn_forward_max)
    slopef, _, r2f = linear_fit_slope(v[mask_fd], j[mask_fd])
    rdyn = 1000.0 / abs(slopef) if np.isfinite(slopef) and slopef != 0 else float("nan")

    fit = diode_fit(v, j, config.diode_fit_min, config.diode_fit_max)

    result: Dict[str, object] = {
        "Sample": dataset.name,
        "File": str(dataset.path),
        "Title": dataset.metadata.get("title", dataset.name),
        "Light(%)": dataset.metadata.get("light_intensity_percent"),
        "Dark": bool(dataset.metadata.get("is_dark", False)),
        "N": len(v),
        "Vmin": float(np.min(v)),
        "Vmax": float(np.max(v)),

        # Key metrics first, with short names.
        f"Jrev(-{vr:.1f}V)": abs(jn) if np.isfinite(jn) else float("nan"),
        f"Jfwd(+{vr:.1f}V)": abs(jp) if np.isfinite(jp) else float("nan"),
        f"RR({vr:.1f}V)": rr,
        "Rsh0": rsh0,
        "Jmin": float(abs_j[idx_min_abs]),
        "V@Jmin": float(v[idx_min_abs]),
        "Rdyn+": rdyn,
        "n": fit["n"],
        "J0": fit["J0"],
        "fitR2": fit["fitR2"],
        "fitN": fit["fitN"],

        # Details.
        "RshFitR2": r20,
        "RdynFitR2": r2f,
        "RshWindow": config.rsh_window,
        "RdynWindow": f"{config.rdyn_forward_min}-{config.rdyn_forward_max}",
        "DiodeWindow": f"{config.diode_fit_min}-{config.diode_fit_max}",
    }

    for vv in config.metric_voltages:
        jv = interp_current(v, j, vv)
        result[f"J({vv:+.3f}V)"] = jv
        result[f"|J|({vv:+.3f}V)"] = abs(jv) if np.isfinite(jv) else float("nan")
        result[f"log|J|({vv:+.3f}V)"] = np.log10(abs(jv)) if np.isfinite(jv) and abs(jv) > 0 else float("nan")

    return result


def compact_metric_columns(df_columns) -> List[str]:
    preferred = [
        "Sample",
        "Jrev(-0.5V)",
        "Jfwd(+0.5V)",
        "RR(0.5V)",
        "Rsh0",
        "Jmin",
        "V@Jmin",
        "Rdyn+",
        "n",
        "J0",
        "fitR2",
        "Light(%)",
        "Dark",
    ]
    cols = [c for c in preferred if c in df_columns]
    if not cols:
        cols = list(df_columns)
    return cols
