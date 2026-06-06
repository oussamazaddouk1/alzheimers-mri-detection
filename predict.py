import tensorflow as tf
import numpy as np 
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

def predict_image(image_path):
	
	model_path = ('/home/zaddouk/Documents/JOBINTECK/DL/Alzheimer_Detection_Project/models/Alzahmyer_model_predict1.keras')
	print('loading model...')
	model = load_model(model_path)
	
	class_names = ['MildDemented'
			, 'ModerateDemented'
			, 'NonDemented'
			, 'VeryMildDemented']
	print(f"looking at image MRI"
		f" : {image_path}")
	
	img = image.load_img(image_path,
		target_size = (128,128))
	img_array = image.img_to_array(img)
	img_array = img_array/255.0

	img_array = tf.expand_dims(img_array,0)
	predictions = model.predict(
			img_array)
	predicted_index = np.argmax(
			predictions[0])
	predicted_class = class_names[
			predicted_index]
	confidence = 100*predictions[0][
			predicted_index]
	print("Diagnosis ALZHAYMER...")
	print(f"Diagnosis :"
		f" {predicted_class} ")
	print(f"Confidence : {confidence:.2f}"
			"%sure")
	return predicted_class,confidence 
