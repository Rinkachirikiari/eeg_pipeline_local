from sklearn.metrics import confusion_matrix, classification_report
import torch

def evaluate_model(model, test_loader):
    all_preds = []
    all_labels = []
    for batch_x, batch_y in test_loader:
        with torch.no_grad():
            outputs = model(batch_x)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cuda().numpy())
            all_labels.extend(batch_y.cuda().numpy())

    print("Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))
    print("Classification Report:")
    print(classification_report(all_labels, all_preds))
