    """Mengembalikan WAPE dari satu metode/window."""
    result = backtest_method_details(values, method)
    return result["wape"]


# =========================================================
# AVAILABLE METHODS
# =========================================================

def get_available_methods(history_count: int) -> List[str]:
    """Menentukan kandidat metode secara otomatis berdasarkan histori.

    Aturan sistem:
        - < 2 bulan  : belum cukup untuk backtest MA/WMA.
        - 2 bulan     : MA2 dan WMA2 dapat dihitung, tetapi forecast
                        utama tetap membutuhkan minimal 3 bulan.
        - 3 bulan     : MA2, MA3, WMA2, WMA3 + XGBoost jika tersedia.
        - 4-5 bulan   : kandidat window sampai 4 bulan.
        - >= 6 bulan  : kandidat window 2, 3, 4, 6 bulan.

    Jadi metode tidak dipaksa. Sistem hanya menjalankan kandidat
    yang memang didukung jumlah histori yang dibaca.
    """
    try:
        history_count = int(history_count)
    except Exception:
        return []

    if history_count < 2:
        return []

    methods = []

    for window in _available_moving_windows(history_count):
        methods.append(f"MA{window}")

    for window in _available_moving_windows(history_count):
        methods.append(f"WMA{window}")

    if XGBOOST_AVAILABLE and history_count >= XGBOOST_MIN_HISTORY:
        methods.append("XGBoost")

    return methods


def _empty_method_result(available=False):
    return {
        "forecast": np.nan,
        "wape": np.nan,
        "actual": [],
        "backtest_forecast": [],
        "available": bool(available),
        "window": None,
        "candidates": [],
    }


def _select_best_candidate(candidates):
    """Memilih kandidat dengan WAPE terendah tanpa memaksakan metode."""
    valid = []

    for candidate in candidates or []:
        wape = candidate.get("wape", np.nan)
        forecast = candidate.get("forecast", np.nan)

        if not np.isfinite(wape):
            continue
        if not np.isfinite(forecast):
            continue

        valid.append(candidate)

    if not valid:
        return None

    # Tie-breaker: WAPE sama -> window lebih besar diprioritaskan
    # agar lebih stabil, lalu urutan kandidat asli dipertahankan.
    valid.sort(
        key=lambda x: (
            float(x["wape"]),
            -(int(x.get("window") or 0)),
        )
    )

    return valid[0]


def evaluate_all_methods(values):
    """Menghitung semua kandidat yang didukung histori.

    Return tetap menyediakan key MA, WMA, dan XGBoost agar kompatibel
    dengan main.py/export.py. MA dan WMA masing-masing berisi hasil
    window terbaik dari keluarga tersebut berdasarkan WAPE.

    Detail seluruh window tersedia di ``candidate_methods``.
    """
    values = np.asarray(values, dtype=float)
    values = np.nan_to_num(
        values,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    values = np.maximum(values, 0.0)

    history_count = len(values)
    available_names = get_available_methods(history_count)

    results = {
        "MA": _empty_method_result(False),
        "WMA": _empty_method_result(False),
        "XGBoost": _empty_method_result(False),
    }

    candidate_methods = {}

    # -----------------------------------------------------
    # MA / WMA: jalankan hanya window yang tersedia
    # -----------------------------------------------------
    for method_name in available_names:
        if method_name == "XGBoost":
            continue

        details = backtest_method_details(values, method_name)
        forecast = forecast_with_method(values, method_name)

        if np.isfinite(forecast):
            forecast = max(0.0, float(forecast))
        else:
            forecast = np.nan

        prefix = "WMA" if method_name.startswith("WMA") else "MA"
        window = _method_window(method_name, values)

        candidate = {
            "method": method_name,
            "family": prefix,
            "window": window,
            "forecast": forecast,
            "wape": details["wape"],
            "actual": details["actual"],
            "backtest_forecast": details["forecast"],
            "available": bool(
                np.isfinite(forecast)
                and np.isfinite(details["wape"])
            ),
        }

        candidate_methods[method_name] = candidate

    for family in ("MA", "WMA"):
        family_candidates = [
            candidate
            for candidate in candidate_methods.values()
            if candidate["family"] == family
        ]

        best_family = _select_best_candidate(family_candidates)

        if best_family is not None: