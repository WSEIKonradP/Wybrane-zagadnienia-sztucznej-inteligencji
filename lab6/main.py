import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow import keras


def prepare_data(dataset, start_index, end_index, history_size):
    X, y = [], []
    for i in range(start_index + history_size, end_index):
        X.append(dataset[i - history_size:i])
        y.append(dataset[i, 0])
    X = np.array(X)
    y = np.array(y)
    return X.reshape((X.shape[0], X.shape[1], 1)), y.reshape(-1, 1)


def run_sinus():
    np.random.seed(0)
    dataset = np.sin(np.arange(500)) + np.random.rand(500) * 0.4
    dataset = dataset.reshape(len(dataset), 1)
    d_min, d_max = dataset.min(), dataset.max()
    dataset = (dataset - d_min) / (d_max - d_min + 1e-9)

    train_split = int(len(dataset) * 0.7)
    past_history = 10

    X_train, y_train = prepare_data(dataset, 0, train_split, past_history)
    X_test, y_test = prepare_data(dataset, train_split, len(dataset), past_history)

    model = keras.Sequential([
        keras.layers.Input(shape=(X_train.shape[1], X_train.shape[2])),
        keras.layers.LSTM(8),
        keras.layers.Dense(y_train.shape[1]),
    ])
    model.compile(loss="mean_squared_error", optimizer=keras.optimizers.Adam(learning_rate=0.001))
    model.fit(X_train, y_train, epochs=70, batch_size=4, validation_split=0.1, verbose=1, shuffle=False)

    y_pred = model.predict(X_test)

    base = os.path.dirname(__file__)
    plt.figure(figsize=(10, 6))
    plt.plot(np.arange(0, len(y_train)), y_train, "b", label="Training Data (History)")
    plt.plot(np.arange(len(y_train), len(y_train) + len(y_test)), y_test, "k", markersize=3, label="Actual Test Data")
    plt.plot(np.arange(len(y_train), len(y_train) + len(y_test)), y_pred, "r--", label="Predicted Data")
    plt.ylabel("Value", fontsize=12)
    plt.xlabel("Step", fontsize=12)
    plt.title("Model Prediction vs Actual Data", fontsize=14)
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.legend(loc="best", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(base, "sinus_wynik.png"))
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(np.arange(len(y_train), len(y_train) + len(y_test)), y_test, "k-", label="Actual Test Data")
    plt.plot(np.arange(len(y_train), len(y_train) + len(y_test)), y_pred, "r--", linewidth=1.5, label="Predicted Data")
    plt.ylabel("Value", fontsize=12)
    plt.xlabel("Time Step", fontsize=12)
    plt.title("Model Prediction vs Actual Data (Test Set)", fontsize=14)
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.legend(loc="best", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(base, "sinus_test.png"))
    plt.close()

    print("Sine: done.")


def run_pm10():
    base = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base, "gios-pjp-data.csv")

    df_gios = pd.read_csv(csv_path, skiprows=1, header=None, usecols=[0, 1], names=["datetime", "pm10"])
    df_gios["pm10"] = pd.to_numeric(df_gios["pm10"], errors="coerce")
    df_gios = df_gios.dropna(subset=["pm10"])
    df_gios = df_gios.drop_duplicates(subset=["datetime"])
    df_gios = df_gios.sort_values("datetime").reset_index(drop=True)
    pm10 = df_gios["pm10"].values.reshape(-1, 1).astype("float32")
    pm_min, pm_max = pm10.min(), pm10.max()
    pm10_scaled = (pm10 - pm_min) / (pm_max - pm_min + 1e-9)

    look_back_pm10 = 24
    X_gios, y_gios = [], []
    for i in range(look_back_pm10, len(pm10_scaled)):
        X_gios.append(pm10_scaled[i - look_back_pm10 : i, 0])
        y_gios.append(pm10_scaled[i, 0])
    X_gios = np.array(X_gios).reshape(-1, look_back_pm10, 1)
    y_gios = np.array(y_gios).reshape(-1, 1)

    train_size = int(len(X_gios) * 0.8)
    X_train_pm, X_test_pm = X_gios[:train_size], X_gios[train_size:]
    y_train_pm, y_test_pm = y_gios[:train_size], y_gios[train_size:]
    print("PM-10 shapes:", X_train_pm.shape, y_train_pm.shape, X_test_pm.shape, y_test_pm.shape)

    seq_shape = (X_train_pm.shape[1], X_train_pm.shape[2])

    def build_lstm_single(shape):
        m = keras.Sequential([
            keras.layers.LSTM(32, input_shape=shape),
            keras.layers.Dense(1),
        ])
        m.compile(optimizer="adam", loss="mse")
        return m

    def build_lstm_stacked(shape):
        m = keras.Sequential([
            keras.layers.LSTM(32, return_sequences=True, input_shape=shape),
            keras.layers.Dropout(0.2),
            keras.layers.LSTM(16),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(1),
        ])
        m.compile(optimizer="adam", loss="mse")
        return m

    def build_gru(shape):
        m = keras.Sequential([
            keras.layers.GRU(32, input_shape=shape),
            keras.layers.Dense(1),
        ])
        m.compile(optimizer="adam", loss="mse")
        return m

    models_pm = {
        "LSTM (1 layer)": build_lstm_single(seq_shape),
        "LSTM (2 layers)": build_lstm_stacked(seq_shape),
        "GRU": build_gru(seq_shape),
    }

    results_pm = {}
    for name, model in models_pm.items():
        model.fit(X_train_pm, y_train_pm, epochs=15, batch_size=32, validation_split=0.1, verbose=0)
        pred = model.predict(X_test_pm, verbose=0)
        mse = np.mean((pred - y_test_pm) ** 2)
        results_pm[name] = {"pred": pred, "mse": mse}
        print(f"{name}: test MSE = {mse:.6f}")

    y_test_inv = y_test_pm * (pm_max - pm_min) + pm_min
    plt.figure(figsize=(12, 5))
    plt.plot(y_test_inv[:500], "k-", alpha=0.7, label="Actual PM-10")
    for name in results_pm:
        pred_inv = results_pm[name]["pred"] * (pm_max - pm_min) + pm_min
        plt.plot(pred_inv[:500], alpha=0.8, label=name)
    plt.xlabel("Time step")
    plt.ylabel("PM-10 (ug/m3)")
    plt.title("PM-10 Forecast - Model Comparison (test set sample)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(base, "pm10_wynik.png"))
    plt.close()

    print("PM10: done.")


if __name__ == "__main__":
    run_sinus()
    run_pm10()
