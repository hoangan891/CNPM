"""
File: src/evaluate.py
Mục đích:
- Đánh giá cả hai mô hình (`balanced_model_final.pth` và `imbalanced_model_final.pth`) trên tập test (`data/test`).
- Tạo biểu đồ (confusion matrix, accuracy bar chart) riêng cho từng mô hình để so sánh hiệu suất.

Các bước thực hiện:
1. Tải dữ liệu test từ `data/test`.
2. Tải cả hai mô hình từ `src/models/`.
3. Đánh giá cả hai mô hình: Tính accuracy tổng quát, Cat, Dog.
4. Vẽ Confusion Matrix và Accuracy Bar Chart riêng cho mỗi mô hình, lưu vào `logs/evaluate/`.
5. Lưu kết quả vào `evaluate.log`.
"""

import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from src.model import CatDogClassifier  # Import từ src/model.py
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision import transforms
from sklearn.metrics import confusion_matrix
import logging
from tqdm import tqdm

# Cấu hình
BALANCED_MODEL_PATH = "src/models/balanced_model_final.pth"
IMBALANCED_MODEL_PATH = "src/models/imbalanced_model_final.pth"
TEST_DIR = "data/test"
LOGS_DIR = "logs/evaluate"
LOG_FILE_PATH = os.path.join(LOGS_DIR, "evaluate.log")
BATCH_SIZE = 32
os.makedirs(LOGS_DIR, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s",
                    handlers=[logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")])

def write_log(message):
    logging.info(message)

def print_screen(message):
    print(message)

class TestDataset(Dataset):
    def __init__(self, test_dir):
        self.test_dir = test_dir
        self.image_paths = []
        self.labels = []
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        for label, category in enumerate(["cat", "dog"]):
            category_dir = os.path.join(test_dir, category)
            for img_name in os.listdir(category_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(category_dir, img_name))
                    self.labels.append(label)  # 0: cat, 1: dog

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        img = self.transform(img)
        label = self.labels[idx]
        return img, label

def load_models():
    write_log("1. Tải cả hai mô hình...")
    print_screen("Đang tải cả hai mô hình...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    balanced_model = CatDogClassifier()
    if os.path.exists(BALANCED_MODEL_PATH):
        balanced_model.load_state_dict(torch.load(BALANCED_MODEL_PATH, map_location=device))
    else:
        raise FileNotFoundError(f"Không tìm thấy mô hình tại: {BALANCED_MODEL_PATH}")
    balanced_model.to(device)
    balanced_model.eval()
    
    imbalanced_model = CatDogClassifier()
    if os.path.exists(IMBALANCED_MODEL_PATH):
        imbalanced_model.load_state_dict(torch.load(IMBALANCED_MODEL_PATH, map_location=device))
    else:
        raise FileNotFoundError(f"Không tìm thấy mô hình tại: {IMBALANCED_MODEL_PATH}")
    imbalanced_model.to(device)
    imbalanced_model.eval()
    
    write_log(f"Đã tải cả hai mô hình, chạy trên: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print_screen(f"Đã tải cả hai mô hình, chạy trên: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    return balanced_model, imbalanced_model, device

def evaluate_model(model, device, test_loader, model_name):
    write_log(f"2. Đánh giá mô hình {model_name} trên tập test...")
    print_screen(f"Đang đánh giá mô hình {model_name}...")
    all_preds = []
    all_labels = []
    total, correct, cat_correct, cat_total, dog_correct, dog_total = 0, 0, 0, 0, 0, 0

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=f"Đánh giá {model_name}", leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            total += labels.size(0)
            correct += (preds == labels).sum().item()
            cat_mask = (labels == 0)
            dog_mask = (labels == 1)
            cat_correct += (preds[cat_mask] == 0).sum().item()
            cat_total += cat_mask.sum().item()
            dog_correct += (preds[dog_mask] == 1).sum().item()
            dog_total += dog_mask.sum().item()

    accuracy = 100 * correct / total
    cat_acc = 100 * cat_correct / cat_total if cat_total > 0 else 0
    dog_acc = 100 * dog_correct / dog_total if dog_total > 0 else 0
    write_log(f"{model_name} - Accuracy tổng quát: {accuracy:.2f}%")
    write_log(f"{model_name} - Cat Accuracy: {cat_acc:.2f}% (Đúng {cat_correct}/{cat_total})")
    write_log(f"{model_name} - Dog Accuracy: {dog_acc:.2f}% (Đúng {dog_correct}/{dog_total})")
    print_screen(f"{model_name}: Accuracy = {accuracy:.2f}%, Cat Acc = {cat_acc:.2f}%, Dog Acc = {dog_acc:.2f}%")
    return all_preds, all_labels, accuracy, cat_acc, dog_acc

def plot_confusion_matrix(preds, labels, model_name):
    write_log(f"3. Vẽ Confusion Matrix cho {model_name}...")
    print_screen(f"Đang vẽ Confusion Matrix cho {model_name}...")
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Cat", "Dog"], yticklabels=["Cat", "Dog"])
    plt.xlabel("Dự đoán")
    plt.ylabel("Thực tế")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.savefig(os.path.join(LOGS_DIR, f"confusion_matrix_{model_name.lower()}.png"))
    plt.close()
    write_log(f"Đã lưu Confusion Matrix vào logs/evaluate/confusion_matrix_{model_name.lower()}.png")

def plot_accuracy_bar(accuracy, cat_acc, dog_acc, model_name):
    write_log(f"4. Vẽ Bar Chart cho Accuracy của {model_name}...")
    print_screen(f"Đang vẽ Bar Chart cho {model_name}...")
    plt.figure(figsize=(8, 6))
    categories = ["Tổng quát", "Cat", "Dog"]
    values = [accuracy, cat_acc, dog_acc]
    bars = plt.bar(categories, values, color=['blue', 'purple', 'brown'])
    plt.ylim(0, 100)
    plt.ylabel("Accuracy (%)")
    plt.title(f"Accuracy - {model_name}")
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1, f"{yval:.2f}%", ha='center', va='bottom')
    plt.savefig(os.path.join(LOGS_DIR, f"accuracy_bar_chart_{model_name.lower()}.png"))
    plt.close()
    write_log(f"Đã lưu Bar Chart vào logs/evaluate/accuracy_bar_chart_{model_name.lower()}.png")

if __name__ == "__main__":
    print_screen("Đang tải dữ liệu test...")
    test_dataset = TestDataset(TEST_DIR)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    write_log(f"Tổng số ảnh test: {len(test_dataset)}, Cat: {sum(1 for l in test_dataset.labels if l == 0)}, Dog: {sum(1 for l in test_dataset.labels if l == 1)}")
    print_screen(f"Tải xong: {len(test_dataset)} ảnh test")

    balanced_model, imbalanced_model, device = load_models()
    
    balanced_preds, balanced_labels, balanced_acc, balanced_cat_acc, balanced_dog_acc = evaluate_model(balanced_model, device, test_loader, "Balanced")
    imbalanced_preds, imbalanced_labels, imbalanced_acc, imbalanced_cat_acc, imbalanced_dog_acc = evaluate_model(imbalanced_model, device, test_loader, "Imbalanced")

    plot_confusion_matrix(balanced_preds, balanced_labels, "Balanced")
    plot_confusion_matrix(imbalanced_preds, imbalanced_labels, "Imbalanced")
    plot_accuracy_bar(balanced_acc, balanced_cat_acc, balanced_dog_acc, "Balanced")
    plot_accuracy_bar(imbalanced_acc, imbalanced_cat_acc, imbalanced_dog_acc, "Imbalanced")
    
    write_log("Đánh giá hoàn tất! Kết quả và biểu đồ được lưu trong logs/evaluate.")
    print_screen("Đánh giá hoàn tất! Kết quả và biểu đồ đã lưu.")