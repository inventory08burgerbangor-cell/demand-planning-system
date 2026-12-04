            "intermediate selalu meng-override forecast."
        ),
    }


def explain_recursive_forecast() -> str:
    """
    Penjelasan singkat yang dapat ditampilkan oleh UI.
    """

    return (
        "Recursive forecasting bekerja bertahap untuk setiap kandidat "
        "metode yang tersedia. MA dan WMA otomatis menyesuaikan window "
        "berdasarkan histori, sedangkan XGBoost digunakan jika histori "
        "mencukupi dan package tersedia. Contoh: jika actual tersedia "
        "sampai Agustus dan target Oktober, metode yang dipakai forecast "
        "September lalu menggunakan hasil tersebut untuk forecast Oktober. "
        "Jika actual September tersedia, actual September digunakan dan "
        "meng-override forecast September. WAPE dihitung dari backtesting "
        "actual historis, lalu Auto Best Method memilih kandidat dengan "
        "WAPE terendah. Forecast recursive intermediate tidak digunakan "
        "untuk menghitung WAPE."
    )


# =========================================================
# MODULE TEST
# =========================================================

if __name__ == "__main__":

    print(
        "=" * 60
    )

    print(
        "FORECASTING MODULE"
    )

    print(
        "=" * 60
    )

    print(
        "XGBoost available :",
        XGBOOST_AVAILABLE,
    )

    print(
        "XGBoost min history :",
        XGBOOST_MIN_HISTORY,
    )

    print(
        "Recursive forecasting :",
        get_recursive_forecasting_status()[
            "enabled"
        ],
    )

    print(
        "Forecast methods      : adaptive MA, WMA, XGBoost"
    )

    print(
        "Best Method selection : lowest WAPE"
    )

    print()

    for count in [
        1,
        2,
        3,
        4,
        6,
        8,
        12,
    ]:

        print(
            f"Histori {count} bulan:"
        )

        print(
            get_available_methods(
                count
            )
        )

        print()

# ---------------------------------------------------------
# CATATAN ARSITEKTUR
# ---------------------------------------------------------
# MA/WMA menjalankan window yang tersedia sesuai jumlah histori.
# WAPE berasal dari walk-forward backtesting actual historis.
# Auto Best Method memilih kandidat dengan WAPE terendah.
# Forecast recursive intermediate tidak dimasukkan ke WAPE.
# Actual intermediate meng-override forecast recursive.
# ---------------------------------------------------------
