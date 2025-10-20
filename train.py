import torch
import torch.nn as nn
import torch.optim as optim
from helper_lib.data_loader import get_data_loader
from helper_lib.model import get_model
from helper_lib.trainer import train_model
from helper_lib.evaluator import evaluate_model

def main():
    BATCH_SIZE = 64
    EPOCHS = 10 
    LEARNING_RATE = 0.001
    DATA_DIR = './data'
    MODEL_SAVE_PATH = 'assignment_cnn_cifar10.pth'

    if torch.backends.mps.is_available():
        device = 'mps'
    elif torch.cuda.is_available():
        device = 'cuda'
    else:
        device = 'cpu'
    print(f"Using device: {device}")

    print("Loading data...")
    train_loader = get_data_loader(DATA_DIR, batch_size=BATCH_SIZE, train=True)
    test_loader = get_data_loader(DATA_DIR, batch_size=BATCH_SIZE, train=False)
    print("Data loaded.")

    model = get_model("AssignmentCNN")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    trained_model = train_model(
        model=model,
        data_loader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=EPOCHS
    )

    print("Evaluating model...")
    evaluate_model(
        model=trained_model,
        data_loader=test_loader,
        criterion=criterion,
        device=device
    )

    print(f"Saving model to {MODEL_SAVE_PATH}...")
    torch.save(trained_model.state_dict(), MODEL_SAVE_PATH)
    print("Model saved successfully.")

if __name__ == "__main__":
    main()