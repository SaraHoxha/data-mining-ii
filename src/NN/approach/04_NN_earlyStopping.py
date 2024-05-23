#In this file me use the n best selected models to solve the problem at hand, we run the model, save the predictions and save the learning plots.
#Load libraries
import keras
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from keras.callbacks import EarlyStopping, ModelCheckpoint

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
num_models = 25
models = []


for i in range(num_models):
    es = EarlyStopping(monitor='val_loss', patience=50,restore_best_weights=True,start_from_epoch=50, verbose=True)
    mc = ModelCheckpoint(f'src/NN/finalmodeltrainingcp/best_model_{i}.keras', monitor='val_loss', save_best_only=True)
#Reconstructing each of the best methods
    reconstructed_model = keras.models.load_model(f'src/NN/Models/keras/bayesian/model_{i}.keras')
    models.append(reconstructed_model)
#Re train, extract the predicted values, plot the final learning curves of each of the n best models
for i in range(num_models):
    print (f'Model_{i}')
    model = models[i]
    history = model.fit(inputs_training, targets_training, epochs=7, validation_split=0.2, validation_data=(inputs_test,targets_test),workers=-1,verbose=1,shuffle=True,callbacks=[es,mc])
    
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