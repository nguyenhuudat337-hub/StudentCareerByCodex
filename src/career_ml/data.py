"""Nạp, kiểm tra chất lượng, chống leakage và chuẩn bị dữ liệu."""
from __future__ import annotations
import io #tạo vùng đệm để ghi thông tin về DataFrame
import json # chuyển dữ liệu python sang JSON để lưu trữ
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from .config import DATA_PATH, EXCLUDE_COLUMNS, ID_COL, TARGET, SEED, TEST_SIZE


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"Không tìm thấy nhãn '{TARGET}' trong CSV") #kiểm tra xem cột nhãn có tồn tại trong dữ liệu không
    if df[TARGET].isna().any():
        raise ValueError("Nhãn có NaN; cần kiểm tra nguồn dữ liệu trước khi huấn luyện") #kiểm tra xem cột nhãn có giá trị NaN không
    return df

#kiểm tra chất lượng dữ liệu 
def audit_data(df):
    """Chỉ quan sát/ghi nhận, không tự động điền/xóa dữ liệu."""
    buff = io.StringIO() #Tạo một đối tượng bộ đệm chuỗi trong bộ nhớ, ghi (write) và đọc (getvalue) chuỗi
    df.info(buf=buff) #ghi thông tin tóm tắt của DataFrame vào buf 
    missing = df.isnull().sum()  # số lượng giá trị thiếu 
    duplicates_all = int(df.duplicated().sum())  # kiểm tra số lượng dòng trùng lặp trong toàn bộ DataFrame
    without_id = df.drop(columns=[ID_COL], errors="ignore") # loại bỏ cột ID_COL khỏi DataFrame để kiểm tra trùng lặp mà không tính cột ID
    duplicates_without_id = int(without_id.duplicated().sum()) #  những dòng trùng lặp mà không tính cột ID
    num = df.select_dtypes(include="number") #chọn các cột có kiểu dữ liệu số
    numeric_checks = {} # tạo một dictionary để lưu trữ các kiểm tra cho các cột số
    for column in num.columns:
        vals = num[column].to_numpy(dtype=float) #chuyển các cột số thành mảng numpy với kiểu dữ liệu float
        valid = vals[np.isfinite(vals)] # lọc ra các giá trị hợp lệ (không phải NaN hoặc vô hạn âm/dương)
        q1, q3 = np.percentile(valid, [25, 75]) if valid.size else (np.nan, np.nan) # tính tứ phân vị (Q1 và Q3) nếu có giá trị hợp lệ, nếu không thì gán NaN
        iqr = q3 - q1 # tính khoảng tứ phân vị (IQR)
        outliers = int(((valid < q1-1.5*iqr) | (valid > q3+1.5*iqr)).sum()) if valid.size else 0 # đếm số lượng ngoại lệ dựa trên IQR nếu có giá trị hợp lệ, nếu không thì gán 0
        numeric_checks[column] = {
            "iqr_outliers_flagged": outliers, # đánh dấu số lượng ngoại lệ dựa trên IQR
            "min": float(valid.min()) if valid.size else None, # nếu có giá trị hợp lệ thì lấy giá trị nhỏ nhất, nếu không thì gán None
            "max": float(valid.max()) if valid.size else None, # nếu có giá trị hợp lệ thì lấy giá trị lớn nhất, nếu không thì gán None
            "infinite": int(np.isinf(vals).sum()), # đếm số lượng giá trị vô hạn trong cột
        }
    # Kiểm tra các cột số có nằm trong khoảng hợp lý hay không
    known_bounds = {"age": (16, 100), "cgpa": (0, 10), "attendance_pct": (0, 100)} #những khoảng giá trị được đề xuất để kiểm tra tính hợp lệ
    bounds_flags = {}
    for name, (lower, upper) in known_bounds.items():
        if name in df.columns:
            vals = pd.to_numeric(df[name], errors="coerce") # chuyển đổi cột thành số, nếu không thể chuyển đổi thì gán NaN
            bounds_flags[name] = {"suggested_range": [lower, upper],
                                  "outside_range": int(((vals < lower) | (vals > upper)).sum())} # đếm số lượng giá trị nằm ngoài khoảng hợp lý
    return {
        "bounds_heuristic_checks": bounds_flags,
        "rows": int(len(df)), "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(), # kiểu dữ liệu của từng cột được chuyển thành chuỗi và lưu vào dictionary
        "info": buff.getvalue(), # thông tin tóm tắt của DataFrame được lấy từ bộ đệm
        "head": df.head(5).replace({np.nan: None}).to_dict(orient="records"), 
        "missing_by_column": missing.astype(int).to_dict(), # đếm số lượng giá trị thiếu theo từng cột và lưu vào dictionary
        "missing_total": int(missing.sum()), # tổng số lượng giá trị thiếu trong toàn bộ DataFrame
        "duplicate_rows": duplicates_all,
        "duplicate_rows_without_student_id": duplicates_without_id, # đếm số lượng dòng trùng lặp mà không tính cột ID
        "target_counts": df[TARGET].value_counts().astype(int).to_dict(),
        "numeric_ranges": numeric_checks,
    }


# Chuẩn bị dữ liệu cho huấn luyện và kiểm tra
def prepare_xy(df, excluded=EXCLUDE_COLUMNS):
    if df[TARGET].isna().any(): # kiểm tra xem cột nhãn có giá trị NaN không
        raise ValueError("Nhãn bị thiếu")
    # loại bỏ cột nhãn và các cột bị loại trừ khỏi DataFrame để tạo tập đặc trưng X
    X = df.drop(columns=[TARGET, *excluded], errors="ignore").copy() 
    if X.empty or X.shape[1] == 0: # kiểm tra xem tập đặc trưng X có rỗng hoặc không có cột nào không
        raise ValueError("Không có đặc trưng đầu vào hợp lệ")
    y_encoder = LabelEncoder() # tạo một đối tượng LabelEncoder để mã hóa nhãn
    y_encoded = y_encoder.fit_transform(df[TARGET].astype(str)) # mã hóa cột nhãn thành các giá trị số nguyên
    return X, pd.Series(y_encoded, index=df.index, name=TARGET), y_encoder


def split_data(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)
# random_state: mỗi lần chạy lại code với cùng một random_state sẽ cho ra cùng một kết quả chia dữ liệu.

def input_schema(X_train):
    """Chỉ học các lựa chọn nhập liệu từ Train (không truy cập Test)."""
    result = {}
    for col in X_train.columns:
        s = X_train[col]
        if pd.api.types.is_numeric_dtype(s):
            nonnull = s.dropna().astype(float)
            result[col] = {
                "kind": "numeric", "min": float(nonnull.min()),
                "max": float(nonnull.max()), "median": float(nonnull.median()),
                "integer": bool(pd.api.types.is_integer_dtype(s)),
            }
        else:
            vals = sorted(map(str, s.dropna().unique().tolist()))
            result[col] = {"kind": "categorical", "choices": vals,
                           "default": str(s.mode().iloc[0]) if not s.mode().empty else vals[0]}
    return result


def json_dump(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
