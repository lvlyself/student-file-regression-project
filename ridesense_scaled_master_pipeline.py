
# ============================================================
# RIDESENSE AI - FINAL MASTER PIPELINE
# REGRESSION PROBLEM
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import AdaBoostRegressor

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error
)


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_data(path):

    df = pd.read_csv(path)

    print("\n[DATA LOADED]", df.shape)

    return df


# ============================================================
# 2. MISSING VALUE HANDLING
# ============================================================

def handle_missing(df):

    df = df.copy()

    for col in df.columns:

        if df[col].dtype != np.number:

            df[col] = df[col].fillna(
                df[col].mode()[0]
            )

        else:

            df[col] = df[col].fillna(
                df[col].median()
            )

    print("\n[MISSING VALUES HANDLED]")

    return df


# ============================================================
# 3. WINSORIZATION
# ============================================================

def winsorize(df, num_cols):

    df = df.copy()

    for col in num_cols:

        q1 = df[col].quantile(0.25)

        q3 = df[col].quantile(0.75)

        lower = q1 - 1.5 * (q3 - q1)

        upper = q3 + 1.5 * (q3 - q1)

        df[col] = np.clip(
            df[col],
            lower,
            upper
        )

    print("\n[WINSORIZATION COMPLETED]")

    return df


# ============================================================
# 4. LOG TRANSFORMATION
# ============================================================

def log_transform(df, num_cols):

    df = df.copy()

    for col in num_cols:

        if (df[col] >= 0).all():

            df[col] = np.log1p(df[col])

    print("\n[LOG TRANSFORMATION COMPLETED]")

    return df


# ============================================================
# 5. FEATURE SELECTION
# ============================================================

def feature_selection(X, y):

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X, y)

    importance = model.feature_importances_

    threshold = np.mean(importance)

    selected_cols = X.columns[
        importance >= threshold
    ]

    print("\nSelected Features:", len(selected_cols))

    return X[selected_cols]


# ============================================================
# 6. ENCODING
# ============================================================

def encode(df, target):

    X = df.drop(columns=[target])

    y = df[target]

    X = pd.get_dummies(
        X,
        drop_first=True
    )

    return X, y


# ============================================================
# 7. TRAIN TEST SPLIT
# ============================================================

def split(X, y):

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )


# ============================================================
# 8. SCALING
# ============================================================

def scale(X_train, X_test):

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test)

    print("\n[SCALING COMPLETED]")

    return X_train_scaled, X_test_scaled


# ============================================================
# 9. MODELS
# ============================================================

def get_models():

    return {

        "LinearRegression": LinearRegression(),

        "KNNRegressor": KNeighborsRegressor(),

        "DecisionTree": DecisionTreeRegressor(
            random_state=42
        ),

        "RandomForest": RandomForestRegressor(
            random_state=42
        ),

        "AdaBoost": AdaBoostRegressor(
            random_state=42
        )
    }


# ============================================================
# 10. EVALUATION
# ============================================================

def evaluate(
        model,
        X_train,
        X_test,
        y_train,
        y_test
):

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    mse = mean_squared_error(y_test, pred)

    rmse = np.sqrt(mse)

    mae = mean_absolute_error(y_test, pred)

    mape = mean_absolute_percentage_error(
        y_test,
        pred
    )

    result = {

        "MSE": round(mse, 2),

        "RMSE": round(rmse, 2),

        "MAE": round(mae, 2),

        "MAPE": round(mape, 4)
    }

    return result


# ============================================================
# 11. RUN PIPELINE
# ============================================================

def run_pipeline(path):

    df = load_data(path)

    target = "ride_fare"

    # ========================================================
    # STEP 1 - MISSING VALUES
    # ========================================================

    df = handle_missing(df)

    # ========================================================
    # NUMERICAL COLUMNS
    # ========================================================

    num_cols = df.select_dtypes(
        include=np.number
    ).columns

    num_cols = [
        col for col in num_cols
        if col != target
    ]

    # ========================================================
    # STEP 2 - WINSORIZATION
    # ========================================================

    df_w = winsorize(df, num_cols)

    # ========================================================
    # STEP 3 - LOG TRANSFORMATION
    # ========================================================

    df_l = log_transform(df, num_cols)

    # ========================================================
    # EXPERIMENT 1 - BASE DATA
    # ========================================================

    X, y = encode(df, target)

    X_train, X_test, y_train, y_test = split(X, y)

    models = get_models()

    print("\n===== BASE DATA RESULTS =====")

    base_results = []

    for name, model in models.items():

        res = evaluate(
            model,
            X_train,
            X_test,
            y_train,
            y_test
        )

        res["Model"] = name

        base_results.append(res)

    base_df = pd.DataFrame(base_results)

    # ========================================================
    # EXPERIMENT 2 - SCALED DATA
    # ========================================================

    X, y = encode(df, target)

    X_train, X_test, y_train, y_test = split(X, y)

    X_train_scaled, X_test_scaled = scale(
        X_train,
        X_test
    )

    print("\n===== SCALED DATA RESULTS =====")

    scaled_results = []

    for name, model in models.items():

        res = evaluate(
            model,
            X_train_scaled,
            X_test_scaled,
            y_train,
            y_test
        )

        res["Model"] = name

        scaled_results.append(res)

    scaled_df = pd.DataFrame(scaled_results)

    # ========================================================
    # EXPERIMENT 3 - WINSORIZED DATA
    # ========================================================

    X, y = encode(df_w, target)

    X_train, X_test, y_train, y_test = split(X, y)

    X_train_scaled, X_test_scaled = scale(
        X_train,
        X_test
    )

    print("\n===== WINSORIZED DATA RESULTS =====")

    win_results = []

    for name, model in models.items():

        res = evaluate(
            model,
            X_train_scaled,
            X_test_scaled,
            y_train,
            y_test
        )

        res["Model"] = name

        win_results.append(res)

    win_df = pd.DataFrame(win_results)

    # ========================================================
    # EXPERIMENT 4 - LOG TRANSFORM
    # ========================================================

    X, y = encode(df_l, target)

    X_train, X_test, y_train, y_test = split(X, y)

    X_train_scaled, X_test_scaled = scale(
        X_train,
        X_test
    )

    print("\n===== LOG TRANSFORM RESULTS =====")

    log_results = []

    for name, model in models.items():

        res = evaluate(
            model,
            X_train_scaled,
            X_test_scaled,
            y_train,
            y_test
        )

        res["Model"] = name

        log_results.append(res)

    log_df = pd.DataFrame(log_results)

    # ========================================================
    # EXPERIMENT 5 - FEATURE SELECTION
    # ========================================================

    X, y = encode(df, target)

    X = feature_selection(X, y)

    X_train, X_test, y_train, y_test = split(X, y)

    X_train_scaled, X_test_scaled = scale(
        X_train,
        X_test
    )

    print("\n===== FEATURE SELECTION RESULTS =====")

    fs_results = []

    for name, model in models.items():

        res = evaluate(
            model,
            X_train_scaled,
            X_test_scaled,
            y_train,
            y_test
        )

        res["Model"] = name

        fs_results.append(res)

    fs_df = pd.DataFrame(fs_results)

    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print("\n\n========== FINAL COMPARISON ==========\n")

    print(
        "\nBASE DATA\n",
        base_df.sort_values(
            "RMSE",
            ascending=True
        )
    )

    print(
        "\nSCALED DATA\n",
        scaled_df.sort_values(
            "RMSE",
            ascending=True
        )
    )

    print(
        "\nWINSORIZED DATA\n",
        win_df.sort_values(
            "RMSE",
            ascending=True
        )
    )

    print(
        "\nLOG TRANSFORM DATA\n",
        log_df.sort_values(
            "RMSE",
            ascending=True
        )
    )

    print(
        "\nFEATURE SELECTION DATA\n",
        fs_df.sort_values(
            "RMSE",
            ascending=True
        )
    )

    return (
        base_df,
        scaled_df,
        win_df,
        log_df,
        fs_df
    )


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    run_pipeline(
        "ridesense_dataset.csv"
    )
