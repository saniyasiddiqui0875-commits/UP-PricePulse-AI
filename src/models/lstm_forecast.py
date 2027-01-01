
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR


SECTORS = ["rural", "urban"]
LOOKBACK = 12
EPOCHS = 150
BATCH_SIZE = 8
RANDOM_SEED = 42


def build_model():

    model = Sequential([
        tf.keras.Input(shape=(LOOKBACK, 1)),
        LSTM(16, activation="tanh"),
        Dropout(0.2),
        Dense(8, activation="relu"),
        Dense(1)
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="mse"
    )

    return model


def forecast_sector(sector):

    print(f"\nPreparing {sector.upper()} LSTM model...")

    data_path = (
        PROCESSED_DATA_DIR / f"{sector}_lstm_data.npz"
    )

    scaler_path = (
        PROCESSED_DATA_DIR / f"{sector}_lstm_scaler.joblib"
    )

    data = np.load(data_path)

    X_train = data["X_train"]
    y_train = data["y_train"]
    actual = data["test_actual"]
    dates = data["test_dates"]

    scaler = joblib.load(scaler_path)

    # Reproducibility
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    # Build model
    model = build_model()

    early_stopping = EarlyStopping(
        monitor="loss",
        patience=15,
        restore_best_weights=True
    )

    # Train model
    history_fit = model.fit(
        X_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=False,
        callbacks=[early_stopping],
        verbose=0
    )

    # Recursive forecasting
    # Last training target is September 2023.
    # It must be included before forecasting October 2023.
    history = (
        list(X_train[-1, :, 0])
        + [float(y_train[-1])]
    )

    predictions_scaled = []

    for step in range(len(actual)):

        input_sequence = np.array(
            history[-LOOKBACK:]
        ).reshape(1, LOOKBACK, 1)

        prediction = model.predict(
            input_sequence,
            verbose=0
        )[0, 0]

        predictions_scaled.append(float(prediction))

        # Use predicted value, never actual test value
        history.append(float(prediction))

    # Convert predictions to original inflation scale
    predictions = scaler.inverse_transform(
        np.array(predictions_scaled).reshape(-1, 1)
    ).flatten()

    # Evaluate only available actual observations
    valid = ~np.isnan(actual)

    mae = mean_absolute_error(
        actual[valid],
        predictions[valid]
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual[valid],
            predictions[valid]
        )
    )

    # Save forecast results
    results = pd.DataFrame({
        "date": dates,
        "actual": actual,
        "predicted": predictions
    })

    results["sector"] = sector.title()

    output_path = (
        REPORTS_DIR / f"{sector}_lstm_forecasts.csv"
    )

    results.to_csv(output_path, index=False)

    # Save trained model
    model_path = (
        PROCESSED_DATA_DIR / f"{sector}_lstm_model.keras"
    )

    model.save(model_path)

    # Display results
    print(f"\n{sector.upper()} LSTM RESULTS")
    print("-" * 40)

    print("Training sequences:", len(X_train))
    print("Input shape:", X_train.shape)
    print("Evaluated forecasts:", valid.sum())
    print("Training epochs:", len(history_fit.history["loss"]))

    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    print("Forecast file:", output_path)
    print("Model file:", model_path)

    return {
        "sector": sector.title(),
        "observations": int(valid.sum()),
        "MAE": mae,
        "RMSE": rmse
    }


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("UP PRICEPULSE AI")
    print("LSTM FOOD INFLATION FORECASTING")
    print("=" * 50)

    all_results = []

    for sector in SECTORS:

        result = forecast_sector(sector)
        all_results.append(result)

    comparison = pd.DataFrame(all_results)

    comparison_path = (
        REPORTS_DIR / "lstm_model_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    print("\nFINAL LSTM COMPARISON")
    print("-" * 40)
    print(comparison.to_string(index=False))

    print("\nComparison saved:", comparison_path)


if __name__ == "__main__":
    main()
