"""Tạo 12 cấu hình từ 3 mô hình và 4 trường hợp chọn đặc trưng."""           
from __future__ import annotations
from functools import partial
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif, RFE, SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from .config import SEED, FOLDS

#tiền xử lý và chọn đặc trưng nằm trong Pipeline để mỗi fold chỉ fit trên phần Train của fold, tránh leakage.

# tiền xử lý dữ liệu: chuẩn hóa các cột số và one-hot encode các cột phân loại
def make_preprocessor(X_train):
    num = X_train.select_dtypes(include=np.number).columns.tolist() # lấy tên các cột số từ DataFrame X_train
    cat = X_train.select_dtypes(exclude=np.number).columns.tolist() # lấy tên các cột không phải số từ DataFrame X_train
    if X_train.isna().any().any(): # kiểm tra xem có giá trị NaN trong DataFrame X_train không
        raise ValueError("Có missing trong X: cần xác định cách xử lý có căn cứ trước khi fit")
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat), 
        # OneHotEncoder chuyển đổi các cột phân loại thành các cột nhị phân (0 hoặc 1) cho mỗi giá trị duy nhất trong cột đó
        # handle_unknown="ignore" có nghĩa là nếu gặp giá trị chưa thấy trong dữ liệu huấn luyện, nó sẽ bỏ qua thay vì gây lỗi. 
        # sparse_output=False có nghĩa là đầu ra sẽ là một mảng dày đặc thay vì ma trận thưa.
    ], remainder="drop", sparse_threshold=0, verbose_feature_names_out=True)

# tạo cross-validation strategy: StratifiedKFold với số lượng fold được xác định bởi FOLDS, 
# shuffle dữ liệu trước khi chia và sử dụng SEED để đảm bảo kết quả có thể tái lập.
def make_cv():
    return StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

#khởi tạo mô hình dựa trên tên được cung cấp, với các siêu tham số mặc định.
def make_estimator(name):
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=600, solver="lbfgs", random_state=SEED)
    # max_iter: số vòng lặp thuật toán có thể thực hiện,Trong quá trình huấn luyện, thuật toán liên tục điều chỉnh trọng số để giảm hàm mất mát 
    # solver="lbfgs": thuật toán giúp tìm kiếm các trọng số phù hợp để tối ưu hóa hàm mất mát
    # random_state=SEED: đảm bảo rằng quá trình huấn luyện có thể tái tạo được kết quả giống nhau khi chạy lại mô hình với cùng dữ liệu và cùng các tham số khác.
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=SEED)
    # n_estimators=100: số lượng cây quyết định trong rừng ngẫu nhiên.
    # n_jobs=1: số lượng luồng CPU được sử dụng để huấn luyện mô hình. 
    # random_state=SEED: đảm bảo rằng quá trình huấn luyện có thể tái tạo được kết quả giống nhau khi chạy lại mô hình với cùng dữ liệu và cùng các tham số khác.
    if name == "XGBoost":
        return XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                             subsample=1.0, colsample_bytree=1.0,
                             objective="multi:softprob", eval_metric="mlogloss",
                             tree_method="hist", n_jobs=1, random_state=SEED)
    # n_estimators=100: số lượng cây quyết định trong mô hình XGBoost.
    # max_depth=4: độ sâu tối đa của mỗi cây quyết định.
    # learning_rate=0.1: tốc độ học tập, xác định mức độ điều chỉnh trọng số trong mỗi vòng lặp huấn luyện.
    # subsample=1.0
    raise KeyError(name)


def mixed_mutual_info(X, y, *, n_numeric):
    """Đánh dấu các cột One-Hot là rời rạc khi tính MI."""
    X = np.asarray(X)

    if X.ndim != 2 or not 0 <= n_numeric <= X.shape[1]:
        raise ValueError("Số cột số không khớp dữ liệu sau tiền xử lý.")

    # ColumnTransformer xuất nhánh num trước, nhánh cat sau.
    discrete_mask = np.zeros(X.shape[1], dtype=bool)
    discrete_mask[n_numeric:] = True

    return mutual_info_classif(
        X,
        y,
        discrete_features=discrete_mask,
        random_state=SEED,
    )

#lựa chọn phương pháp dặc trưng
def make_selector(fs, n_numeric=None):
    if fs == "None":
        return "passthrough"
    if fs == "Filter":
        if n_numeric is None:
            raise ValueError("Filter cần biết số cột của nhánh num.")

        return SelectKBest(
            score_func=partial(
                mixed_mutual_info,
                n_numeric=n_numeric,
            ),
            k=16,
        )
    if fs == "Wrapper":
        return RFE(estimator=LogisticRegression(max_iter=400, solver="lbfgs", random_state=SEED),
                   n_features_to_select=16, step=0.3)
    if fs == "Embedded":
        return SelectFromModel(estimator=RandomForestClassifier(
            n_estimators=60, max_depth=12, n_jobs=1, random_state=SEED),
            threshold="median")
    raise KeyError(fs)


def make_pipeline(X_train, name, fs):
    n_numeric = len(
        X_train.select_dtypes(include=np.number).columns
    )

    return Pipeline([
        ("preprocess", make_preprocessor(X_train)), # tiền xử lý dữ liệu 
        ("fs", make_selector(fs, n_numeric=n_numeric)), # lựa chọn đặc trưng
        ("clf", make_estimator(name)), # khởi tạo mô hình dựa trên tên được cung cấp, với các siêu tham số mặc định.
    ])

# hàm này tạo một lưới tham số (parameter grid) cho GridSearchCV dựa trên tên mô hình, phương pháp lựa chọn đặc trưng và preset được chỉ định.
def param_grid(name, fs, preset="quick"):
    """Grid không tham chiếu Test; mọi FS có 2 k/threshold khi nâng cấp preset."""
    if preset == "quick":
        base = {
            "Logistic Regression": {"clf__C": [0.5, 1.0]},
            "Random Forest": {"clf__n_estimators": [60, 100]},
            "XGBoost": {"clf__learning_rate": [0.07, 0.12]},
        }
        options = {"Filter": [12], "Wrapper": [12], "Embedded": ["median"]}
    elif preset == "standard":
        base = {
            "Logistic Regression": {"clf__C": [0.3, 1, 3]},
            "Random Forest": {"clf__n_estimators": [100, 160], "clf__max_depth": [None, 12]},
            "XGBoost": {"clf__learning_rate": [0.05, 0.1], "clf__max_depth": [3, 5]},
        }
        options = {"Filter": [12, 24], "Wrapper": [12, 24], "Embedded": ["median", "mean"]}
    elif preset == "full":
        base = {
            "Logistic Regression": {"clf__C": [0.1, 1, 10], "clf__solver": ["lbfgs"], "clf__penalty": ["l2"]},
            "Random Forest": {"clf__n_estimators": [100, 200], "clf__max_depth": [None, 12],
                              "clf__min_samples_split": [2, 5]},
            "XGBoost": {"clf__n_estimators": [100, 200], "clf__max_depth": [3, 5],
                        "clf__learning_rate": [0.05, 0.1], "clf__subsample": [0.8, 1.0]},
        }
        options = {"Filter": [12, 24, 32], "Wrapper": [12, 24, 32], "Embedded": ["median", "mean"]}
    else:
        raise ValueError(preset)
    grid = dict(base[name])
    if fs == "Filter":
        grid["fs__k"] = options[fs]
    elif fs == "Wrapper":
        grid["fs__n_features_to_select"] = options[fs]
    elif fs == "Embedded":
        grid["fs__threshold"] = options[fs]
    return grid


def feature_names_after_fs(model):
    all_names = model.named_steps["preprocess"].get_feature_names_out()
    selector = model.named_steps["fs"]
    mask = np.ones(len(all_names), dtype=bool) if selector == "passthrough" else selector.get_support()
    return np.asarray(all_names)[mask].tolist()
