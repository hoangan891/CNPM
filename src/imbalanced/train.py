"""
File: src/imbalanced/train.py
Mục đích:
- Huấn luyện mô hình `CatDogClassifier` trên dữ liệu từ `data/train_data.csv` (Cat:Dog ≈ 3:1).
- Không áp dụng phương pháp cân bằng dữ liệu.
- In thông báo đơn giản ra màn hình, ghi log chi tiết có thời gian vào file.

Các bước thực hiện:
1. Tải dữ liệu: Đọc từ `data/train_data.csv`, kiểm tra số lượng mẫu và tỷ lệ Cat:Dog.
2. Khởi tạo mô hình: Tạo mô hình CNN (`CatDogClassifier`) và chọn thiết bị (CPU/GPU).
3. Đánh giá K-Fold: Chia dữ liệu thành 5 fold, chọn mô hình tốt nhất dựa trên Balanced Accuracy.
4. Huấn luyện cuối: Dùng mô hình tốt nhất để huấn luyện trên toàn bộ dữ liệu.
5. Vẽ biểu đồ: So sánh loss, accuracy, lưu vào `logs/imbalanced/train`.
6. Lưu mô hình: Lưu mô hình cuối cùng thành `imbalanced_model_final.pth`.
"""

import os
import torch
import torch.optim as optim
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
from ..model import CatDogClassifier
import logging
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# Cấu hình tham số (giữ giống balanced để so sánh)
EPOCHS = 10
LEARNING_RATE = 0.001
STEP_SIZE = 5
GAMMA = 0.5
BATCH_SIZE = 32
NUM_FOLDS = 5

MODEL_DIR = "src/models"
LOGS_DIR = "logs/imbalanced/train"
LOG_FILE_PATH = os.path.join(LOGS_DIR, "train.log")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s",
                    handlers=[logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")])

def write_log(message):
    logging.info(message)

def print_screen(message):
    print(message)

class CustomDataset(Dataset):
    def __init__(self, image_paths, labels):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        img = self.transform(img)
        label = self.labels[idx]
        return img, label

def load_data():
    write_log("1. Tải dữ liệu từ file CSV...")
    print_screen("Đang tải dữ liệu...")
    csv_path = 'data/train_data.csv'
    df = pd.read_csv(csv_path)
    if df['path'].isnull().sum() > 0 or not all(df['path'].apply(os.path.exists)):
        raise ValueError("Dữ liệu trong CSV không hợp lệ.")
    
    cat_count = sum(df['label'] == 0)
    dog_count = sum(df['label'] == 1)
    total_samples = len(df)
    write_log(f"Tổng số mẫu: {total_samples}, Cat: {cat_count}, Dog: {dog_count}")
    print_screen(f"Tải xong: {total_samples} mẫu, {cat_count} Cat, {dog_count} Dog")
    
    imbalance_ratio = cat_count / dog_count if dog_count > 0 else float('inf')
    write_log(f"Tỷ lệ không cân bằng (Cat/Dog): {imbalance_ratio:.2f}")
    print_screen(f"Tỷ lệ Cat/Dog: {imbalance_ratio:.2f} (không cân bằng)")
    return df

def initialize_model():
    write_log("2. Khởi tạo mô hình...")
    print_screen("Khởi tạo mô hình...")
    model = CatDogClassifier()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    write_log(f"Chạy trên: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    write_log(f"Số tham số mô hình: {model.count_parameters()}")
    print_screen(f"Chạy trên: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print_screen(f"Số tham số mô hình: {model.count_parameters()}")
    return model, device

def evaluate_model(model, device, data_loader):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    cat_correct, cat_total, dog_correct, dog_total = 0, 0, 0, 0
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            cat_mask = (labels == 0)
            dog_mask = (labels == 1)
            cat_correct += (preds[cat_mask] == 0).sum().item()
            cat_total += cat_mask.sum().item()
            dog_correct += (preds[dog_mask] == 1).sum().item()
            dog_total += dog_mask.sum().item()
    
    avg_loss = total_loss / len(data_loader)
    accuracy = 100 * correct / total
    cat_acc = 100 * cat_correct / cat_total if cat_total > 0 else 0
    dog_acc = 100 * dog_correct / dog_total if dog_total > 0 else 0
    return avg_loss, accuracy, cat_acc, dog_acc

def train_model(model, device, train_loader, val_loader=None, fold=None):
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()  # Không dùng class_weight
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=STEP_SIZE, gamma=GAMMA)

    train_losses, val_losses, val_accs, cat_accs, dog_accs = [], [], [], [], []

    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct, total = 0, 0, 0
        desc = f"Fold {fold + 1} - Epoch {epoch + 1}/{EPOCHS}" if fold is not None else f"Final - Epoch {epoch + 1}/{EPOCHS}"
        progress_bar = tqdm(train_loader, desc=desc, leave=False)

        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
            progress_bar.set_postfix(loss=loss.item())

        train_loss = total_loss / len(train_loader)
        train_acc = 100 * correct / total
        train_losses.append(train_loss)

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
        scheduler.step()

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

    if val_loader:
        balanced_acc = (cat_accs[-1] + dog_accs[-1]) / 2
        return model, (train_losses, val_losses, val_accs, cat_accs, dog_accs), balanced_acc
    return model, (train_losses, val_losses, val_accs, cat_accs, dog_accs)

def plot_results(fold_results, final_result, best_fold):
    write_log("5. Vẽ biểu đồ so sánh kết quả huấn luyện...")
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    for fold, (train_losses, val_losses, _, _, _) in enumerate(fold_results):
        color = 'green' if fold == best_fold else 'gray'
        plt.plot(val_losses, label=f"Fold {fold + 1} Val", color=color)
    plt.plot(final_result[0], label="Final Train Loss", color="red", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Comparison (Imbalanced)")
    plt.legend()

    plt.subplot(1, 3, 2)
    for fold, (_, _, val_accs, _, _) in enumerate(fold_results):
        color = 'green' if fold == best_fold else 'gray'
        plt.plot(val_accs, label=f"Fold {fold + 1} Val", color=color)
    plt.plot(final_result[2], label="Final Train Acc", color="blue", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy Comparison (Imbalanced)")
    plt.legend()

    plt.subplot(1, 3, 3)
    for fold, (_, _, _, cat_accs, dog_accs) in enumerate(fold_results):
        color = 'green' if fold == best_fold else 'gray'
        plt.plot(cat_accs, label=f"Fold {fold + 1} Cat", linestyle='--', color=color)
        plt.plot(dog_accs, label=f"Fold {fold + 1} Dog", color=color)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("K-Fold Per-Class Accuracy (Imbalanced)")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(LOGS_DIR, "imbalanced_training_comparison_plot.png"))
    plt.close()
    write_log("Đã lưu biểu đồ so sánh tại logs/imbalanced/train/imbalanced_training_comparison_plot.png")

def save_final_model(model):
    write_log("6. Lưu mô hình cuối cùng...")
    print_screen("Lưu mô hình cuối cùng...")
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "imbalanced_model_final.pth"))
    print_screen("Đã lưu mô hình tại src/models/imbalanced_model_final.pth")
    write_log("Đã lưu mô hình tại src/models/imbalanced_model_final.pth")

if __name__ == "__main__":
    df = load_data()
    fold_results = []
    best_fold = 0
    best_balanced_acc = -1
    best_model = None

    for fold in range(NUM_FOLDS):
        print_screen(f"\n--- Fold {fold + 1} ---")
        write_log(f"--- Fold {fold + 1} ---")
        train_df = df[df['kfold'] != fold]
        val_df = df[df['kfold'] == fold]
        train_dataset = CustomDataset(train_df['path'].values, train_df['label'].values)
        val_dataset = CustomDataset(val_df['path'].values, val_df['label'].values)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)  # Không dùng sampler
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

        model, device = initialize_model()
        model, results, balanced_acc = train_model(model, device, train_loader, val_loader, fold)
        fold_results.append(results)

        if balanced_acc > best_balanced_acc:
            best_balanced_acc = balanced_acc
            best_fold = fold
            best_model = model

    avg_val_acc = sum(results[2][-1] for results in fold_results) / NUM_FOLDS
    avg_cat_acc = sum(results[3][-1] for results in fold_results) / NUM_FOLDS
    avg_dog_acc = sum(results[4][-1] for results in fold_results) / NUM_FOLDS
    write_log(f"K-Fold Average: Val Acc = {avg_val_acc:.2f}%, Cat Acc = {avg_cat_acc:.2f}%, Dog Acc = {avg_dog_acc:.2f}%")
    write_log(f"Best Fold: {best_fold + 1} with Balanced Acc = {best_balanced_acc:.2f}%")
    summary = (f"\nTổng kết K-Fold:\n"
               f"- Trung bình 5 Fold: Val Acc = {avg_val_acc:.2f}%, Cat Acc = {avg_cat_acc:.2f}%, Dog Acc = {avg_dog_acc:.2f}%\n"
               f"- Chọn Fold {best_fold + 1} (Balanced Acc = {best_balanced_acc:.2f}%) làm mô hình tốt nhất.")
    print_screen(summary)
    write_log(summary)

    write_log("5. Huấn luyện tiếp từ mô hình tốt nhất trên toàn bộ dữ liệu...")
    print_screen("\n--- Huấn luyện cuối trên toàn bộ dữ liệu ---")
    full_dataset = CustomDataset(df['path'].values, df['label'].values)
    full_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, shuffle=True)  # Không dùng sampler
    best_model, final_result = train_model(best_model, device, full_loader)

    plot_results(fold_results, final_result, best_fold)
    save_final_model(best_model)