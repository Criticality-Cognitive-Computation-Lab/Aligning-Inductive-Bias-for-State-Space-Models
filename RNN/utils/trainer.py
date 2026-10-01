import torch
from torch.nn.utils import clip_grad_norm_
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total, correct, loss_sum = 0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        preds = model(x)
        loss = criterion(preds, y)
        loss.backward()
        
        clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()

        loss_sum += loss.item() * x.size(0)
        _, pred_label = preds.max(1)
        correct += (pred_label == y).sum().item()
        total += x.size(0)

    return loss_sum / total, correct / total


def test_epoch(model, loader, criterion, device):
    model.eval()
    total, correct, loss_sum = 0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)

            preds = model(x)
            loss = criterion(preds, y)

            loss_sum += loss.item() * x.size(0)
            _, pred_label = preds.max(1)
            correct += (pred_label == y).sum().item()
            total += x.size(0)

    return loss_sum / total, correct / total



