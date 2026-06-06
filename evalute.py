import tensorflow as tf 
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import image_dataset_from_directory
import os
from data_loader import load_data
import numpy as np 
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt 
import seaborn  as sns
def evalute():
	_,nor_data = load_data()
	model_path =( "/home/zaddouk/Documents/DL"
			"/Alzheimer_Detection_Project"
			"/models/Alzahmyer_model_predict1.keras")
	modele = load_model(model_path)
	print("model loaded.")
	dataset_path =( "/home/zaddouk/Documents"
                        "/DL/Alzheimer_Detection_Project"
                                "/data/raw")
	image_size = (128,128)
	batch_size = 32
	val_dataset = tf.keras.utils.image_dataset_from_directory(
        dataset_path,
        validation_split=0.2,
        subset='validation',
        seed=123,
        image_size=image_size,
        batch_size=batch_size
          )
	class_names = val_dataset.class_names
	loss, accrussy = modele.evaluate(nor_data)
	print(f"Final Accuracy :{accrussy*100:.2f}%")
	print(f"Final Loss : {loss:.4f}")
	true_labels = np.concatenate([y for x,y in  nor_data], axis = 0)
	predictions = modele.predict(nor_data)
	predicted_labels = np.argmax(predictions, axis = 1)
	print("CALSSIFACTION REPORT.")
	print(classification_report(true_labels,predicted_labels,
			 target_names = class_names,
			 zero_division = 0))
	print("saving Confusion matrix image...")
	cm = confusion_matrix(true_labels,predicted_labels)
	
	sns.heatmap(cm, annot=True, fmt = 'd', cmap = 'Blues',
			 xticklabels=class_names, 
			yticklabels = class_names)
	plt.title("Alzjeimer's AI-Confusion Matrix")
	plt.ylabel('True Realty (Doctor)')
	plt.xlabel('AI Prediction')
	plt.tight_layout()
	plt.savefig('/home/zaddouk/Documents/DL'
			'/Alzheimer_Detection_Project'
			'/reports/figure/confusion_matrix.png')
	plt.show()
	
if __name__== "__main__":
	evalute()

