import os
import glob
import csv
import logging
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch.utils.data import random_split
from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np

from gcn import GCN
from utils.reconstruct import compute_supervoxel_path, load_label_volume, save_like, paint_volume_from_nodes

# Parameters
GRAPH_DIR = "Results/Graphs"
LOG_DIR = "Results/GCN_logs"
RESULT_MASKS_DIR = "Results/GCN_masks"
EPOCHS = 500
BATCH_SIZE = 4
HIDDEN_DIM1 = 32
HIDDEN_DIM2 = 16
LEARNING_RATE = 1e-3
TEST_RATIO = 0.2
THRESHOLD = 0.5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#TODO: Loss function to be defined, optimizer to be defined, scheduler to be defined
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    total_nodes = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits = model(batch.x, batch.edge_index)
        loss = criterion(logits, batch.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_nodes
        total_nodes += batch.num_nodes
    return total_loss / total_nodes

@torch.no_grad()
def write_masks_for_loader(model, loader, device, out_dir, threshold=0.5):
    """
    For each graph in the loader, compute logits -> probs (softmax) -> hard labels,
    then write:
      - <patient_id>_mask.nii.gz  (uint8 0/1)
      - <patient_id>_prob.nii.gz  (uint8 0..255)
    """
    os.makedirs(out_dir, exist_ok=True)
    model.eval()

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index)          # [sum_nodes, 2]
        probs = F.softmax(logits, dim=1)[:, 1]             # [sum_nodes] in [0,1]

        # Split collated batch back to individual graphs
        ptr = batch.ptr
        G = ptr.numel() - 1
        patient_ids = list(batch.pid) if hasattr(batch, "pid") else [f"graph_{i}" for i in range(G)]

        for g in range(G):
            s, e = ptr[g].item(), ptr[g+1].item()
            sv_ids_g = batch.sv_ids[s:e]
            p_g = probs[s:e].detach().cpu().numpy()            # [n_g], float [0,1]
            y_g = (p_g >= threshold).astype(np.uint8)          # [n_g], 0/1
            p_byte = np.clip(np.rint(p_g * 255.0), 0, 255).astype(np.uint8)

            patient_id = patient_ids[g]
            label_path = compute_supervoxel_path(patient_id)
            print(f"Processing {patient_id}: {label_path}")
            if label_path is None or not os.path.exists(label_path):
                logging.warning(f"[FINAL WRITE] Missing label volume for {patient_id}. Skipping.")
                continue

            lbl_arr, lbl_img = load_label_volume(label_path)

            # Hard mask (0/1)
            hard_vol = paint_volume_from_nodes(lbl_arr, sv_ids_g, y_g, out_dtype=np.uint8)
            save_like(lbl_img, hard_vol, os.path.join(out_dir, f"{patient_id}_mask.nii.gz"), dtype=np.uint8)

            # Probability mask (0..255)
            prob_vol = paint_volume_from_nodes(lbl_arr, sv_ids_g, p_byte, out_dtype=np.uint8)
            save_like(lbl_img, prob_vol, os.path.join(out_dir, f"{patient_id}_prob.nii.gz"), dtype=np.uint8)


def eval_epoch(model, loader, device, criterion, out_dir=None, threshold=0.5):
    model.eval()
    ys, preds = [], []
    total_loss, total_nodes = 0, 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index)
            loss = criterion(logits, batch.y)
            total_loss += loss.item() * batch.num_nodes
            total_nodes += batch.num_nodes
            ys.append(batch.y.cpu())
            preds.append(logits.argmax(dim=1).cpu())

    ys = torch.cat(ys).numpy()
    preds = torch.cat(preds).numpy()
    accuracy = (ys == preds).mean()
    precision = precision_score(ys, preds, zero_division=0)
    recall = recall_score(ys, preds, zero_division=0)
    f1 = f1_score(ys, preds, zero_division=0)
    avg_loss = total_loss / total_nodes if total_nodes > 0 else 0
    return avg_loss, precision, recall, f1, accuracy

def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(LOG_DIR, "train.log")),
            logging.StreamHandler()
        ]
    )

    # Load graphs
    logging.info("Loading graphs...")
    graph_files = sorted(glob.glob(os.path.join(GRAPH_DIR, "*.pt")))
    dataset = [torch.load(f, weights_only=False) for f in graph_files]
    logging.info(f"Loaded {len(dataset)} graphs")

    # Split train/test by graph
    n_test = int(len(dataset) * TEST_RATIO)
    n_train = len(dataset) - n_test
    train_ds, test_ds = random_split(dataset, [n_train, n_test]) # type: ignore
    logging.info(f"Train/Test split: {n_train} / {n_test}")
    
    # Dataloaders
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True) # type: ignore
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE) # type: ignore

    # Initialize model, optimizer, and loss function
    in_ch = dataset[0].num_node_features
    model = GCN(in_ch, HIDDEN_DIM1, HIDDEN_DIM2).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Class weights from all training nodes
    all_labels = torch.cat([d.y for d in train_ds]).long() # type: ignore
    counts = torch.bincount(all_labels)
    weights = (counts.sum() / (2 * counts.float())).to(DEVICE)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)

    #TODO: Include segmentation metrics

    # Prepare metrics CSV
    metrics_path = os.path.join(LOG_DIR, "metrics.csv")
    with open(metrics_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "test_loss", "test_accuracy", "test_precision", "test_recall", "test_f1"])

    best_f1 = 0.0
    best_path = os.path.join(LOG_DIR, "best_model.pt")
    
    # Train loop
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
        test_loss, prec, rec, f1, acc = eval_epoch(model, test_loader, DEVICE, criterion)
    
        logging.info(f"Epoch {epoch:03d} | Train Loss: {train_loss:.4f} | Test Loss: {test_loss:.4f} | Acc: {acc:.3f} | P: {prec:.3f} | R: {rec:.3f} | F1: {f1:.3f}")

        # Append metrics
        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, test_loss, acc, prec, rec, f1])

        # Checkpoint best model
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), best_path)
            logging.info(f"  Saved new best model (F1={f1:.3f})")

    logging.info(f"Training finished. Best model: {best_path} (F1={best_f1:.3f})")
    
    # Load best checkpoint and write  final mask
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=DEVICE))
        write_masks_for_loader(model, test_loader, DEVICE, out_dir=RESULT_MASKS_DIR, threshold=THRESHOLD)
        logging.info(f"Wrote final test masks to: {RESULT_MASKS_DIR}")
    else:
        logging.warning("Best checkpoint not found; skipping final mask writing.")

if __name__ == '__main__':
    main()