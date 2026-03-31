import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, balanced_accuracy_score, confusion_matrix
from tqdm import tqdm
from config import Config
from dataset import build_dataloader
from model import build_model
from utils import save_checkpoint, load_checkpoint, seed_everything


def train(cfg):
    seed_everything()
    model = build_model(cfg)
    model = model.to(cfg.device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smooth)
    train_loader = build_dataloader(cfg, split="train")
    val_loader = build_dataloader(cfg, split="val")
    best_f1 = 0
    patience = 0
    for epoch in range(cfg.epochs):
        model.train()
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            imgs, labels = imgs.to(cfg.device), labels.to(cfg.device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
        # Validation
        model.eval()
        all_preds, all_targets, all_probs = [], [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(cfg.device), labels.to(cfg.device)
                logits = model(imgs)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                preds = probs.argmax(axis=1)
                all_preds.extend(preds.tolist())
                all_targets.extend(labels.cpu().tolist())
                all_probs.append(probs)
        all_probs = np.vstack(all_probs)
        macro_f1 = f1_score(all_targets, all_preds, average="macro")
        bal_acc = balanced_accuracy_score(all_targets, all_preds)
        auc = roc_auc_score(all_targets, all_probs[:,1])
        print(f"Val Macro F1: {macro_f1:.3f}, Balanced Acc: {bal_acc:.3f}, AUC: {auc:.3f}")
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            patience = 0
            save_checkpoint(model, f"{cfg.output_dir}/best_model.pt")
        else:
            patience += 1
            if patience > cfg.early_stopping:
                print("Early stopping.")
                break

def evaluate(cfg, checkpoint):
    model = build_model(cfg)
    model = load_checkpoint(model, checkpoint, device=cfg.device)
    model = model.to(cfg.device)
    test_loader = build_dataloader(cfg, split="test")
    all_preds, all_targets, all_probs = [], [], []
    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="Test"):
            imgs, labels = imgs.to(cfg.device), labels.to(cfg.device)
            logits = model(imgs)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
            all_preds.extend(preds.tolist())
            all_targets.extend(labels.cpu().tolist())
            all_probs.append(probs)
    all_probs = np.vstack(all_probs)
    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro")
    bal_acc = balanced_accuracy_score(all_targets, all_preds)
    auc = roc_auc_score(all_targets, all_probs[:,1])
    cm = confusion_matrix(all_targets, all_preds)
    print(f"Test Accuracy: {acc:.3f}, Macro F1: {macro_f1:.3f}, Balanced Acc: {bal_acc:.3f}, AUC: {auc:.3f}")
    print(f"Confusion Matrix:\n{cm}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "eval"], required=True)
    parser.add_argument("--config", default="config.py")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()
    cfg = Config()
    if args.mode == "train":
        train(cfg)
    elif args.mode == "eval":
        if not args.checkpoint:
            print("Please provide --checkpoint for evaluation.")
        else:
            evaluate(cfg, args.checkpoint)
