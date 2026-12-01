from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
from sklearn.linear_model import LogisticRegression
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "samples" / "my_expressions.npz"
MEME_DIR = BASE_DIR / "assets" / "memes"

LABELS = {
    ord("1"): "happy",
    ord("2"): "surprised",
    ord("3"): "angry",
    ord("4"): "neutral",
}

mp_face_mesh = mp.solutions.face_mesh


def extract_features(landmarks) -> np.ndarray | None:
    """Chuẩn hóa tọa độ các điểm quanh mắt, lông mày và miệng theo kích thước khuôn mặt."""
    pts = np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float32)

    # Dùng khoảng cách giữa hai thái dương/má làm thang đo chuẩn hóa
    left_cheek = pts[234]
    right_cheek = pts[454]
    face_width = np.linalg.norm(left_cheek - right_cheek)
    if face_width < 1e-5:
        return None

    nose_tip = pts[1]
    # Lấy nhóm điểm quanh miệng, mắt trên/dưới, lông mày
    key_indices = [
        61, 291, 0, 17, 13, 14,          # Miệng (khóe trái/phải, môi trên/dưới, trong miệng)
        159, 145, 386, 374,              # Mắt trái & phải
        105, 334, 70, 300, 107, 336      # Lông mày
    ]
    selected = (pts[key_indices] - nose_tip) / face_width
    return selected.flatten()


def load_meme(label: str, size: tuple[int, int] = (420, 420)) -> np.ndarray:
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        img_path = MEME_DIR / f"{label}{ext}"
        if img_path.exists():
            img = cv2.imread(str(img_path))
            if img is not None:
                return cv2.resize(img, size)

    # Ảnh dự phòng nếu chưa chép file meme
    canvas = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    canvas[:] = (40, 40, 40)
    cv2.putText(
        canvas, f"MEME: {label.upper()}", (45, size[1] // 2),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2
    )
    return canvas


def main() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    MEME_DIR.mkdir(parents=True, exist_ok=True)

    X_list: list[np.ndarray] = []
    y_list: list[str] = []
    clf: LogisticRegression | None = None

    if DATA_PATH.exists():
        saved = np.load(DATA_PATH, allow_pickle=True)
        X_list = list(saved["X"])
        y_list = list(saved["y"])
        if len(set(y_list)) >= 2:
            clf = LogisticRegression(max_iter=1000).fit(np.array(X_list), np.array(y_list))
            print(f"Đã tải {len(y_list)} mẫu và train xong model.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Không mở được camera. Hãy kiểm tra quyền truy cập camera.")

    current_label = "neutral"

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:
        print("Phím tắt: [1]=happy, [2]=surprised, [3]=angry, [4]=neutral để thu mẫu | [T]=train lại | [Q]=thoát")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            feat = None
            if results.multi_face_landmarks:
                feat = extract_features(results.multi_face_landmarks[0].landmark)
                if feat is not None and clf is not None:
                    probs = clf.predict_proba(feat.reshape(1, -1))[0]
                    best_idx = int(np.argmax(probs))
                    if probs[best_idx] > 0.55:
                        current_label = str(clf.classes_[best_idx])

            # Hiển thị hướng dẫn và trạng thái trên frame camera
            cv2.putText(
                frame, f"Expression: {current_label} | Samples: {len(y_list)}",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2
            )
            cv2.putText(
                frame, "[1]Happy [2]Surprised [3]Angry [4]Neutral | [T]Train [Q]Quit",
                (15, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1
            )

            meme_img = load_meme(current_label, size=(frame.shape[0], frame.shape[0]))
            combined = np.hstack((frame, meme_img))
            cv2.imshow("Face Meme Studio", combined)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key in LABELS and feat is not None:
                label_name = LABELS[key]
                X_list.append(feat)
                y_list.append(label_name)
                np.savez(DATA_PATH, X=np.array(X_list), y=np.array(y_list))
                print(f"Đã lưu mẫu '{label_name}' (tổng: {len(y_list)})")
            elif key == ord("t"):
                if len(set(y_list)) >= 2:
                    clf = LogisticRegression(max_iter=1000).fit(np.array(X_list), np.array(y_list))
                    current_label = str(clf.classes_[0])
                    print("Train thành công! Các lớp:", list(clf.classes_))
                else:
                    print("Cần thu ít nhất 2 loại biểu cảm khác nhau trước khi train.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()