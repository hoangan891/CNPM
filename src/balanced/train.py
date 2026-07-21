"""
File: src/balanced/train.py
Mục đích:
- Huấn luyện mô hình `CatDogClassifier` trên dữ liệu từ `data/train_data.csv` (tạo bởi src/process_data.py).
- Áp dụng phương pháp cân bằng dữ liệu để cải thiện hiệu suất trên dữ liệu không cân bằng gốc (Cat:Dog ≈ 3:1).
- In thông báo đơn giản ra màn hình, ghi log chi tiết có thời gian vào file.

Các bước thực hiện:
1. Tải dữ liệu: Đọc từ `data/train_data.csv`, kiểm tra số lượng mẫu và tỷ lệ Cat:Dog.
2. Khởi tạo mô hình: Tạo mô hình CNN (`CatDogClassifier`) và chọn thiết bị (CPU/GPU).
3. Cân bằng dữ liệu:
   - Sử dụng Weighted Random Sampling để điều chỉnh tỷ lệ Cat:Dog trong mỗi batch.
   - Kết hợp Weighted Loss Function để tăng chi phí khi dự đoán sai lớp thiểu số (Dog).
   - Ghi log chi tiết: Phương pháp, cách thực hiện, kết quả cân bằng (tỷ lệ trong batch, trọng số).
4. Đánh giá K-Fold: Chia dữ liệu thành 5 fold, chọn mô hình tốt nhất dựa trên Balanced Accuracy.
5. Huấn luyện cuối: Dùng mô hình tốt nhất để huấn luyện trên toàn bộ dữ liệu.
6. Vẽ biểu đồ: So sánh loss, accuracy, và phân bố mẫu trong batch, lưu vào `logs/balanced/train`.
7. Lưu mô hình: Lưu mô hình cuối cùng thành `balanced_model_final.pth`.
"""

import os
import torch
import torch.optim as optim
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
from ..model import CatDogClassifier  # Import tương đối từ src/model.py
import logging
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import seaborn as sns

# Cấu hình tham số
EPOCHS = 10  # Số epoch huấn luyện
LEARNING_RATE = 0.001  # Tốc độ học
STEP_SIZE = 5  # Số epoch để giảm learning rate
GAMMA = 0.5  # Hệ số giảm learning rate
BATCH_SIZE = 32  # Kích thước batch
NUM_FOLDS = 5  # Số fold trong K-Fold cross-validation

MODEL_DIR = "src/models"  # Thư mục lưu mô hình
LOGS_DIR = "logs/balanced/train"  # Thư mục lưu log và biểu đồ
LOG_FILE_PATH = os.path.join(LOGS_DIR, "train.log")
os.makedirs(MODEL_DIR, exist_ok=True)  # Tạo thư mục nếu chưa có
os.makedirs(LOGS_DIR, exist_ok=True)

# Cấu hình logging để ghi chi tiết vào file
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s",
                    handlers=[logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")])

def write_log(message):
    """Ghi thông tin chi tiết vào file log."""
    logging.info(message)

def print_screen(message):
    """In thông báo ngắn gọn ra màn hình."""
    print(message)

class CustomDataset(Dataset):
    """
    Dataset tùy chỉnh để tải và xử lý ảnh chó/mèo.
    - Input: Đường dẫn ảnh (image_paths) và nhãn (labels).
    - Output: Tensor ảnh và nhãn tương ứng.
    """
    def __init__(self, image_paths, labels):
        self.image_paths = image_paths  # Danh sách đường dẫn ảnh
        self.labels = labels  # Danh sách nhãn (0: Cat, 1: Dog)
        # Transform cơ bản cho tất cả ảnh
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),  # Đổi kích thước ảnh về 128x128
            transforms.ToTensor(),  # Chuyển ảnh thành tensor
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Chuẩn hóa giá trị pixel
        ])

    def __len__(self):
        """Trả về số lượng mẫu trong dataset."""
        return len(self.image_paths)

    def __getitem__(self, idx):
        """Lấy một mẫu (ảnh và nhãn) tại chỉ số idx."""
        img = Image.open(self.image_paths[idx]).convert("RGB")  # Mở ảnh và chuyển sang RGB
        img = self.transform(img)  # Áp dụng transform
        label = self.labels[idx]  # Lấy nhãn
        return img, label

def load_data():
    """
    Bước 1: Tải dữ liệu từ file CSV và kiểm tra tỷ lệ chó/mèo.
    - Đọc từ `data/train_data.csv` (tạo bởi src/process_data.py).
    - Quét dữ liệu, đếm số mẫu Cat và Dog, tính tỷ lệ không cân bằng.
    """
    write_log("1. Tải dữ liệu từ file CSV...")
    print_screen("Đang tải dữ liệu...")
    csv_path = 'data/train_data.csv'  # Đường dẫn đến file CSV chứa danh sách ảnh và nhãn
    df = pd.read_csv(csv_path)  # Đọc file CSV vào DataFrame
    # Kiểm tra dữ liệu có hợp lệ không
    if df['path'].isnull().sum() > 0 or not all(df['path'].apply(os.path.exists)):
        raise ValueError("Dữ liệu trong CSV không hợp lệ: Có đường dẫn rỗng hoặc không tồn tại.")
    
    # Đếm số mẫu Cat (label=0) và Dog (label=1)
    cat_count = sum(df['label'] == 0)
    dog_count = sum(df['label'] == 1)
    total_samples = len(df)
    write_log(f"Tổng số mẫu: {total_samples}, Cat: {cat_count}, Dog: {dog_count}")
    print_screen(f"Tải xong: {total_samples} mẫu, {cat_count} Cat, {dog_count} Dog")
    
    # Tính tỷ lệ không cân bằng
    imbalance_ratio = cat_count / dog_count if dog_count > 0 else float('inf')
    write_log(f"Tỷ lệ không cân bằng (Cat/Dog): {imbalance_ratio:.2f}")
    print_screen(f"Tỷ lệ Cat/Dog: {imbalance_ratio:.2f} (không cân bằng)")
    return df  # Trả về DataFrame chứa thông tin dữ liệu

def initialize_model():
    """
    Bước 2: Khởi tạo mô hình CatDogClassifier và chọn thiết bị.
    - Tạo mô hình CNN từ src/model.py.
    - Chuyển mô hình sang GPU nếu có, nếu không dùng CPU.
    """
    write_log("2. Khởi tạo mô hình...")
    print_screen("Khởi tạo mô hình...")
    model = CatDogClassifier()  # Tạo instance của mô hình CNN
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Chọn thiết bị
    model.to(device)  # Chuyển mô hình sang thiết bị
    write_log(f"Chạy trên: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    write_log(f"Số tham số mô hình: {model.count_parameters()}")
    print_screen(f"Chạy trên: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print_screen(f"Số tham số mô hình: {model.count_parameters()}")
    return model, device

def evaluate_model(model, device, data_loader):
    """
    Đánh giá mô hình trên tập dữ liệu (validation hoặc test).
    - Tính loss trung bình, accuracy tổng quát, và accuracy riêng cho Cat/Dog.
    """
    model.eval()  # Chuyển sang chế độ đánh giá
    total_loss, correct, total = 0, 0, 0
    cat_correct, cat_total, dog_correct, dog_total = 0, 0, 0, 0
    criterion = nn.CrossEntropyLoss()  # Hàm mất mát để tính loss
    
    with torch.no_grad():  # Không tính gradient trong quá trình đánh giá
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)  # Dự đoán từ mô hình
            loss = criterion(outputs, labels)  # Tính loss
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)  # Lấy nhãn dự đoán
            correct += (preds == labels).sum().item()  # Đếm số dự đoán đúng
            total += labels.size(0)  # Tổng số mẫu
            
            # Tính accuracy riêng cho Cat và Dog
            cat_mask = (labels == 0)
            dog_mask = (labels == 1)
            cat_correct += (preds[cat_mask] == 0).sum().item()
            cat_total += cat_mask.sum().item()
            dog_correct += (preds[dog_mask] == 1).sum().item()
            dog_total += dog_mask.sum().item()
    
    avg_loss = total_loss / len(data_loader)  # Loss trung bình
    accuracy = 100 * correct / total  # Accuracy tổng quát (%)
    cat_acc = 100 * cat_correct / cat_total if cat_total > 0 else 0  # Accuracy cho Cat (%)
    dog_acc = 100 * dog_correct / dog_total if dog_total > 0 else 0  # Accuracy cho Dog (%)
    return avg_loss, accuracy, cat_acc, dog_acc

def get_weighted_sampler(labels):
    """
    Bước 3.1: Áp dụng Weighted Random Sampling để cân bằng dữ liệu trong batch.
    - Phương pháp: Gán trọng số nghịch đảo với số mẫu của mỗi lớp (Dog cao hơn Cat).
    - Cách thực hiện: Sử dụng WeightedRandomSampler để lấy mẫu ngẫu nhiên, đảm bảo tỷ lệ Cat:Dog gần 1:1 trong batch.
    - Kết quả: Tỷ lệ Cat:Dog trong batch được ghi log và vẽ biểu đồ để kiểm tra.
    """
    write_log("3.1. Bắt đầu cân bằng dữ liệu bằng Weighted Random Sampling...")
    write_log("- Phương pháp: Weighted Random Sampling")
    write_log("- Lý do: Dữ liệu gốc không cân bằng (Cat:Dog ≈ 3:1), cần tăng tỷ lệ xuất hiện của Dog trong batch mà không thay đổi dữ liệu gốc.")
    
    # Tính số mẫu của mỗi lớp
    class_counts = [sum(labels == 0), sum(labels == 1)]  # [Số Cat, Số Dog]
    weights = [1.0 / class_counts[label] for label in labels]  # Trọng số nghịch đảo
    sampler = WeightedRandomSampler(weights, len(labels), replacement=True)  # Tạo sampler
    
    # Ghi log chi tiết
    write_log(f"- Số mẫu gốc: Cat = {class_counts[0]}, Dog = {class_counts[1]}")
    write_log(f"- Trọng số áp dụng: Cat = {1.0/class_counts[0]:.4f}, Dog = {1.0/class_counts[1]:.4f}")
    write_log("- Cách thực hiện: Mỗi mẫu được lấy ngẫu nhiên với xác suất tỷ lệ nghịch với số lượng lớp của nó.")
    write_log("- Mục tiêu: Đảm bảo tỷ lệ Cat:Dog trong mỗi batch gần 1:1.")
    return sampler

def plot_batch_distribution(train_loader):
    """
    Bước 3.2: Kiểm tra và ghi log kết quả cân bằng bằng Weighted Random Sampling.
    - Vẽ biểu đồ phân bố mẫu trong batch.
    - Tính tỷ lệ Cat:Dog thực tế trong batch và ghi log.
    """
    write_log("3.2. Kiểm tra kết quả cân bằng bằng biểu đồ phân bố mẫu trong batch...")
    labels_in_batch = []
    for _, labels in train_loader:
        labels_in_batch.extend(labels.numpy())  # Thu thập nhãn từ tất cả batch
    
    # Tính tỷ lệ Cat:Dog trong batch
    cat_count_batch = sum(1 for label in labels_in_batch if label == 0)
    dog_count_batch = sum(1 for label in labels_in_batch if label == 1)
    total_batch = len(labels_in_batch)
    batch_ratio = cat_count_batch / dog_count_batch if dog_count_batch > 0 else float('inf')
    
    # Ghi log kết quả cân bằng
    write_log(f"- Kết quả cân bằng trong batch: Cat = {cat_count_batch}, Dog = {dog_count_batch}")
    write_log(f"- Tỷ lệ Cat:Dog trong batch: {batch_ratio:.2f}")
    write_log(f"- Tổng số mẫu trong batch: {total_batch}")
    if abs(batch_ratio - 1.0) <= 0.2:
        write_log("- Đánh giá: Tỷ lệ gần 1:1, cân bằng thành công.")
    else:
        write_log("- Đánh giá: Tỷ lệ chưa đạt 1:1, cần kiểm tra lại sampler.")
    
    # Vẽ biểu đồ
    plt.figure(figsize=(8, 5))
    sns.countplot(x=labels_in_batch, hue=labels_in_batch, palette="viridis", legend=False)
    plt.title("Phân bố mẫu trong batch (Sau Weighted Sampling)")
    plt.xlabel("Loại (0: Cat, 1: Dog)")
    plt.ylabel("Số lượng")
    plt.savefig(os.path.join(LOGS_DIR, "batch_distribution.png"))
    plt.close()
    write_log("Đã lưu biểu đồ phân bố batch tại logs/balanced/train/batch_distribution.png")

def train_model(model, device, train_loader, val_loader=None, fold=None):
    """
    Bước 4 & 5: Huấn luyện mô hình với Weighted Loss Function để cân bằng thêm.
    - Phương pháp: Sử dụng CrossEntropyLoss với class_weight để tăng chi phí khi dự đoán sai Dog.
    - Cách thực hiện: Gán trọng số [1.0, 3.0] dựa trên tỷ lệ Cat:Dog ≈ 3:1.
    - Nếu có val_loader: Huấn luyện và đánh giá trong K-Fold.
    - Nếu không: Huấn luyện cuối trên toàn bộ dữ liệu.
    """
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)  # Optimizer
    
    # Bước 3.3: Áp dụng Weighted Loss Function
    write_log("3.3. Áp dụng Weighted Loss Function để cân bằng dữ liệu trong huấn luyện...")
    write_log("- Phương pháp: CrossEntropyLoss với class_weight")
    write_log("- Lý do: Tăng chi phí khi dự đoán sai lớp thiểu số (Dog) để mô hình học tốt hơn trên cả hai lớp.")
    class_weights = torch.tensor([1.0, 3.0]).to(device)  # Trọng số: Cat = 1.0, Dog = 3.0
    criterion = nn.CrossEntropyLoss(weight=class_weights)  # Hàm mất mát cân bằng
    write_log(f"- Trọng số áp dụng: Cat = {class_weights[0]:.1f}, Dog = {class_weights[1]:.1f}")
    write_log("- Cách thực hiện: Hàm mất mát sẽ phạt nặng hơn khi dự đoán sai Dog (lớp thiểu số).")
    write_log("- Mục tiêu: Cải thiện accuracy trên Dog mà không làm giảm quá nhiều trên Cat.")
    
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=STEP_SIZE, gamma=GAMMA)  # Giảm LR

    train_losses, val_losses, val_accs, cat_accs, dog_accs = [], [], [], [], []

    for epoch in range(EPOCHS):
        model.train()  # Chuyển sang chế độ huấn luyện
        total_loss, correct, total = 0, 0, 0
        desc = f"Fold {fold + 1} - Epoch {epoch + 1}/{EPOCHS}" if fold is not None else f"Final - Epoch {epoch + 1}/{EPOCHS}"
        progress_bar = tqdm(train_loader, desc=desc, leave=False)

        # Huấn luyện trên từng batch
        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()  # Xóa gradient cũ
            outputs = model(images)  # Dự đoán
            loss = criterion(outputs, labels)  # Tính loss với trọng số
            loss.backward()  # Lan truyền ngược
            optimizer.step()  # Cập nhật trọng số
            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
            progress_bar.set_postfix(loss=loss.item())

        train_loss = total_loss / len(train_loader)  # Loss trung bình
        train_acc = 100 * correct / total  # Accuracy huấn luyện
        train_losses.append(train_loss)

        # Đánh giá trên tập validation (nếu có)
        if val_loader:
            val_loss, val_acc, cat_acc, dog_acc = evaluate_model(model, device, val_loader)
            val_losses.append(val_loss)
            val_accs.append(val_acc)
            cat_accs.append(cat_acc)
            dog_accs.append(dog_acc)
            write_log(f"{desc}: Train Loss = {train_loss:.4f}, Train Acc = {train_acc:.2f}%, "
                      f"Val Loss = {val_loss:.4f}, Val Acc = {val_acc:.2f}%, "
                      f"Cat Acc = {cat_acc:.2f}%, Dog Acc = {dog_acc:.2f}%")
            print_screen(f"{desc}: Train Loss = {train_loss:.4f}, Val Acc = {val_acc:.2f}%")
        else:
            val_losses.append(None)
            val_accs.append(train_acc)
            cat_accs.append(None)
            dog_accs.append(None)
            write_log(f"{desc}: Train Loss = {train_loss:.4f}, Train Acc = {train_acc:.2f}%")
            print_screen(f"{desc}: Train Loss = {train_loss:.4f}, Train Acc = {train_acc:.2f}%")
        scheduler.step()  # Giảm learning rate

    # Tổng kết nếu trong K-Fold
    if val_loader:
        summary = f"\nTổng kết Fold {fold + 1}:\n"
        summary += f"- Qua {EPOCHS} epoch:\n"
        for e in range(EPOCHS):
            train_change = train_losses[e] - train_losses[e-1] if e > 0 else 0
            val_change = val_losses[e] - val_losses[e-1] if e > 0 and val_losses[e] is not None else 0
            summary += (f"  Epoch {e+1}: Train Loss {train_losses[e]:.4f} ({'giảm' if train_change < 0 else 'tăng'} "
                        f"{abs(train_change):.4f}), Val Loss {val_losses[e]:.4f} ({'giảm' if val_change < 0 else 'tăng'} "
                        f"{abs(val_change):.4f})\n")
        summary += (f"- Kết quả cuối: Val Acc = {val_accs[-1]:.2f}%, Cat Acc = {cat_accs[-1]:.2f}%, "
                    f"Dog Acc = {dog_accs[-1]:.2f}%\n")
        summary += (f"- Mô hình: {'Tốt' if val_accs[-1] > 85 else 'Bình thường'}, "
                    f"{'Cat cao hơn Dog' if cat_accs[-1] > dog_accs[-1] else 'Dog cao hơn Cat'}.")
        print_screen(summary)
        write_log(summary)

    # Trả về mô hình và kết quả
    if val_loader:
        balanced_acc = (cat_accs[-1] + dog_accs[-1]) / 2  # Balanced Accuracy
        return model, (train_losses, val_losses, val_accs, cat_accs, dog_accs), balanced_acc
    return model, (train_losses, val_losses, val_accs, cat_accs, dog_accs)

def plot_results(fold_results, final_result, best_fold):
    """
    Bước 6: Vẽ biểu đồ so sánh kết quả huấn luyện.
    - So sánh loss, accuracy giữa các fold và huấn luyện cuối.
    - Vẽ accuracy riêng cho Cat và Dog trong K-Fold.
    """
    write_log("6. Vẽ biểu đồ so sánh kết quả huấn luyện...")
    plt.figure(figsize=(15, 5))

    # Biểu đồ Loss
    plt.subplot(1, 3, 1)
    for fold, (train_losses, val_losses, _, _, _) in enumerate(fold_results):
        color = 'green' if fold == best_fold else 'gray'
        plt.plot(val_losses, label=f"Fold {fold + 1} Val", color=color)
    plt.plot(final_result[0], label="Final Train Loss", color="red", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Comparison")
    plt.legend()

    # Biểu đồ Accuracy
    plt.subplot(1, 3, 2)
    for fold, (_, _, val_accs, _, _) in enumerate(fold_results):
        color = 'green' if fold == best_fold else 'gray'
        plt.plot(val_accs, label=f"Fold {fold + 1} Val", color=color)
    plt.plot(final_result[2], label="Final Train Acc", color="blue", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy Comparison")
    plt.legend()

    # Biểu đồ Accuracy theo lớp
    plt.subplot(1, 3, 3)
    for fold, (_, _, _, cat_accs, dog_accs) in enumerate(fold_results):
        color = 'green' if fold == best_fold else 'gray'
        plt.plot(cat_accs, label=f"Fold {fold + 1} Cat", linestyle='--', color=color)
        plt.plot(dog_accs, label=f"Fold {fold + 1} Dog", color=color)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("K-Fold Per-Class Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(LOGS_DIR, "training_comparison_plot.png"))
    plt.close()
    write_log("Đã lưu biểu đồ so sánh tại logs/balanced/train/training_comparison_plot.png")

def save_final_model(model):
    """
    Bước 7: Lưu mô hình cuối cùng sau khi huấn luyện.
    - Lưu vào `src/models/balanced_model_final.pth`.
    """
    write_log("7. Lưu mô hình cuối cùng...")
    print_screen("Lưu mô hình cuối cùng...")
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "balanced_model_final.pth"))
    print_screen("Đã lưu mô hình tại src/models/balanced_model_final.pth")
    write_log("Đã lưu mô hình tại src/models/balanced_model_final.pth")

if __name__ == "__main__":
    # Bắt đầu quá trình huấn luyện
    df = load_data()  # Tải dữ liệu từ CSV

    write_log("3. Bắt đầu quá trình cân bằng và huấn luyện...")
    print_screen("Bắt đầu quá trình cân bằng và huấn luyện...")
    fold_results = []  # Lưu kết quả của từng fold
    best_fold = 0
    best_balanced_acc = -1
    best_model = None

    # Bước 4: Thực hiện K-Fold Cross-Validation
    for fold in range(NUM_FOLDS):
        print_screen(f"\n--- Fold {fold + 1} ---")
        write_log(f"--- Fold {fold + 1} ---")
        # Chia dữ liệu thành tập train và validation
        train_df = df[df['kfold'] != fold]
        val_df = df[df['kfold'] == fold]
        train_dataset = CustomDataset(train_df['path'].values, train_df['label'].values)
        val_dataset = CustomDataset(val_df['path'].values, val_df['label'].values)
        
        # Áp dụng Weighted Random Sampling cho tập train
        train_labels = train_df['label'].values
        sampler = get_weighted_sampler(train_labels)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

        # Vẽ biểu đồ phân bố batch cho Fold đầu tiên
        if fold == 0:
            plot_batch_distribution(train_loader)

        # Khởi tạo và huấn luyện mô hình
        model, device = initialize_model()
        model, results, balanced_acc = train_model(model, device, train_loader, val_loader, fold)
        fold_results.append(results)

        # Chọn mô hình tốt nhất dựa trên Balanced Accuracy
        if balanced_acc > best_balanced_acc:
            best_balanced_acc = balanced_acc
            best_fold = fold
            best_model = model

    # Tổng kết K-Fold
    avg_val_acc = sum(results[2][-1] for results in fold_results) / NUM_FOLDS
    avg_cat_acc = sum(results[3][-1] for results in fold_results) / NUM_FOLDS
    avg_dog_acc = sum(results[4][-1] for results in fold_results) / NUM_FOLDS
    write_log(f"K-Fold Average: Val Acc = {avg_val_acc:.2f}%, Cat Acc = {avg_cat_acc:.2f}%, Dog Acc = {avg_dog_acc:.2f}%")
    write_log(f"Best Fold: {best_fold + 1} with Balanced Acc = {best_balanced_acc:.2f}%")
    summary = (f"\nTổng kết K-Fold:\n"
               f"- Trung bình 5 Fold: Val Acc = {avg_val_acc:.2f}%, Cat Acc = {avg_cat_acc:.2f}%, Dog Acc = {avg_dog_acc:.2f}%\n"
               f"- Chọn Fold {best_fold + 1} (Balanced Acc = {best_balanced_acc:.2f}%) làm mô hình tốt nhất.\n"
               f"- Cách chọn: Dùng Balanced Accuracy để ưu tiên mô hình cân bằng giữa Cat và Dog.")
    print_screen(summary)
    write_log(summary)

    # Bước 5: Huấn luyện cuối trên toàn bộ dữ liệu
    write_log("5. Huấn luyện tiếp từ mô hình tốt nhất trên toàn bộ dữ liệu...")
    print_screen("\n--- Huấn luyện cuối trên toàn bộ dữ liệu ---")
    full_dataset = CustomDataset(df['path'].values, df['label'].values)
    full_sampler = get_weighted_sampler(df['label'].values)
    full_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, sampler=full_sampler)
    best_model, final_result = train_model(best_model, device, full_loader)

    # Vẽ biểu đồ và lưu mô hình
    plot_results(fold_results, final_result, best_fold)
    save_final_model(best_model)