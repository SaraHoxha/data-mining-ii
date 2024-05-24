#In this file me use the n best selected models to solve the problem at hand, we run the model, save the predictions and save the learning plots.
#Load libraries
import keras
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report, confusion_matrix
import tensorflow as tf

#Import the datasets
with open('src/NN/preprocess_data/train_data_wKEYvanilla.pkl', 'rb') as f:
  # Load the data from the file
  data = pickle.load(f)

with open('src/NN/preprocess_data/validation_data_wKEYvanilla.pkl', 'rb') as f:
  # Load the data from the file
  data_test = pickle.load(f)# Convert data to a NumPy array

data_array = data.to_numpy()
data_test_array = data_test.to_numpy()
#Data process
#############################

inputs_training = data_array[:, :12]
inputs_training.shape
inputs_training = np.asarray(inputs_training)

targets_training = data_array[:,-12:]
targets_training.shape
targets_training = np.asarray(targets_training)

inputs_test = data_test_array[:,:12]
inputs_test.shape
inputs_test = np.asarray(inputs_test)


targets_test = data_test_array[:,-12:]
targets_test.shape
targets_test = np.asarray(targets_test)


x_train = np.asarray(inputs_training)
x_test = np.asarray(inputs_test)
y_train = np.asarray(targets_training)
y_test = np.asarray(targets_test)

#Number of best models that will be loaded for evaluation
num_models = 10
models = []

for i in range(num_models):
#Reconstructing each of the best methods
    reconstructed_model = keras.models.load_model(f'src/NN/Models/keras/bayesian/third_model_{i}.keras',compile=True)
    models.append(reconstructed_model)
#Re train, extract the predicted values, plot the final learning curves of each of the n best models
for i in range(num_models):
    es = EarlyStopping(monitor='val_loss', patience=10,restore_best_weights=True,start_from_epoch=10, verbose=True,min_delta=0.001)
    mc = ModelCheckpoint(f'src/NN/finalmodeltrainingcp/third_best_model_{i}.keras', monitor='val_loss', save_best_only=True)
    
    print (f'Model_{i}')
    model = models[i]
    history = model.fit(inputs_training, targets_training, epochs=350, validation_split=0.2, validation_data=(inputs_test,targets_test),workers=-1,verbose=1,shuffle=False,callbacks=[es,mc])


    test_pred_labels = model.predict(inputs_test, batch_size=None, verbose="auto", steps=None, callbacks=None)
    # Save the array as a CSV file
    #Saving the final setup of the model
    y_pred_arg=np.argmax(test_pred_labels, axis=1)
    y_test_arg=np.argmax(targets_test, axis=1)
    info1 = ' f1: '+str(f1_score(y_test_arg, y_pred_arg, average="macro"))
    info2 = ' precision: '+ str(precision_score(y_test_arg, y_pred_arg, average="macro"))
    info3 = ' recall: '+str(recall_score(y_test_arg, y_pred_arg, average="macro"))
    with open(f"src/NN/Models/metrics/metrics_{i}.txt", "w") as text_file:
      # Write the information to the file
      text_file.write(info1)
      text_file.write(info2)
      text_file.write(info3)
      print(info1)
      print(info2)
      print(info3)
    
    
    model.save(f'src/NN/Models/final_models/third_model_{i}.keras')
    print(f'Model{i}_best_performing')
    
    ##############################################
    # Create a plot of the training loss and validation loss
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss Categorical crossentropy')
    plt.legend()
    plt.title('Training curves for loss')
    plt.savefig(f'src/NN/plots/loss_model_{i}.png')
    #plt.show()
    plt.clf()

    # Create a plot of the training accuracy and validation accuracy
    plt.plot(history.history['categorical_accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_categorical_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Categorical accuracy')
    plt.legend()
    plt.title('Training curves for accuracy')
    plt.savefig(f'src/NN/plots/acc_model_{i}.png')
    #plt.show()
    plt.clf()