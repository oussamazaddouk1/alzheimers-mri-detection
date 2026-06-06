from data_loader import load_data
from model import cnn_model

normalized_train_dataset, normalized_val_dataset = load_data()
model = cnn_model()

EPOCHS = 10

print("Commence training...")
history = model.fit(
    normalized_train_dataset,
    validation_data=normalized_val_dataset,
    epochs = EPOCHS,
)

print("Done!")

model.save("Alzahmyer_model_predict1.keras")
print("Model saved!")

