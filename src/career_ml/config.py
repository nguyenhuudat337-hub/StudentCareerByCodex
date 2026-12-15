"""Cấu hình chung của dự án. Không sửa dữ liệu gốc."""
#Mục đích chính là tập trung các thông số quan trọng vào một nơi để những file Python khác có thể sử dụng thống nhất, 
#thay vì phải khai báo lại nhiều lần.
from pathlib import Path 

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "college_student_career_selection_dataset.csv"
OUTPUT = ROOT / "outputs"
TARGET = "recommended_career"
ID_COL = "student_id"
SEED = 42
TEST_SIZE = 0.20
FOLDS = 5

# Loại THẬN TRỌNG các biến có nguy cơ được tính sau khi lựa chọn/đánh giá nghề.
# data leakage là hiện tượng mô hình vô tình sử dụng những thông tin mà đáng lẽ tại thời điểm dự đoán thực tế chưa có được
#vì những thông tin này chỉ có sau khi người dùng đã đưa ra quyết định nghề nghiệp, nên việc sử dụng chúng sẽ làm mô hình "học" những thông tin mà trong thực tế không thể có, dẫn đến kết quả đánh giá sai lệch.
POTENTIAL_LEAKAGE = [
    "skill_demand_match_score", "academic_career_match_score",
    "interest_career_match_score", "competency_career_match_score",
    "career_suitability_score", "decision_step", "reward_score",
    "decision_consistency_score", "recommendation_reliability_score",
]
# EXCLUDE_COLUMNS là danh sách các cột cần loại bỏ, bao gồm ID_COL và các biến có nguy cơ rò rỉ dữ liệu.
EXCLUDE_COLUMNS = [ID_COL, *POTENTIAL_LEAKAGE]
MODEL_NAMES = ("Logistic Regression", "Random Forest", "XGBoost")
FS_NAMES = ("None", "Filter", "Wrapper", "Embedded")

# Quick: 2 ứng viên / cấu hình, đủ 12 GridSearchCV và 5-fold, dùng toàn bộ Train.
# Standard: lưới rộng hơn; Full: lưới lớn, có thể tốn nhiều giờ.
GRID_PRESETS = ("quick", "standard", "full")
