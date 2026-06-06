import tensorflow as tf

def load_data():
    # Define paths and hyperparameters
    dataset_path = "/home/zaddouk/Documents/DL/Alzheimer_Detection_Project/data/raw"
    image_size = (128, 128)  # Resize all images to the same dimensions
    batch_size = 32  # The AI will process images in batches of 32 (not patches)

    # 1. Load the training data (80% of dataset)
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        dataset_path,
        validation_split=0.2,
        subset='training',
        seed=123,
        image_size=image_size,
        batch_size=batch_size
    )

    # 2. Load the validation data (20% of dataset)
    val_dataset = tf.keras.utils.image_dataset_from_directory(
        dataset_path,
        validation_split=0.2,
        subset='validation',
        seed=123,
        image_size=image_size,
        batch_size=batch_size
    )

    # 3. Create a layer that divides every pixel by 255
    normalization_layer = tf.keras.layers.Rescaling(1. / 255)

    # 4. Apply normalization to BOTH datasets
    normalized_train_dataset = train_dataset.map(lambda x, y: (normalization_layer(x), y))
    normalized_val_dataset = val_dataset.map(lambda x, y: (normalization_layer(x), y))

    # 5. Optimize performance (Crucial for speed!)
    AUTOTUNE = tf.data.AUTOTUNE
    normalized_train_dataset = normalized_train_dataset.cache().prefetch(buffer_size=AUTOTUNE)
    normalized_val_dataset = normalized_val_dataset.cache().prefetch(buffer_size=AUTOTUNE)

    print("Data loaded, normalized, and optimized successfully!")
    return normalized_train_dataset, normalized_val_dataset
