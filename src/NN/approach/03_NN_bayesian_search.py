#Load libraries
import tensorflow as tf
import kerastuner
import keras
from keras import layers
from kerastuner.tuners import RandomSearch, Hyperband, BayesianOptimization
import pandas as pd
import numpy as np
import json
import pickle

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
# Get the 17 encoded attributes
inputs_training = data_array[:, :12]
inputs_training.shape
inputs_training = np.asarray(inputs_training)
# Get the target class
targets_training = data_array[:,-12:]
targets_training.shape
targets_training = np.asarray(targets_training)
# Get the 17 encoded attributes
inputs_test = data_test_array[:,:12]
inputs_test.shape
inputs_test = np.asarray(inputs_test)
# Get the target class
targets_test = data_test_array[:,-12:]
targets_test.shape
targets_test = np.asarray(targets_test)
#Cast the data as int in order to receive 0's and 1's
x_train = np.asarray(inputs_training)
x_test = np.asarray(inputs_test)
y_train = np.asarray(targets_training)
y_test = np.asarray(targets_test)

train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(32)
test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(32)

#Set up the number of trials for the grid search(Needs to be higher than the number of best models)
trials_to_use = 140 #CHANGE THE TRIALS probably to 2k when i know that everything is running fine.
models_to_pick = 25
epochs_to_use = 35
tuner = 'BayesianOptimization'

#1st pass
""" dnn_layers_ss = [20,40]
    dnn_units_ = [48,86]
    active_func_ss = ['sigmoid','relu']
    optimizer_ss = ['SGD','adam']
    lr_ = [0.001,0.01]
    momentum_ = [0.01,0.1]
    weight_decay_ = [0.01,0.1] """

def build_model(hp):
    #The grid of hyperparams
    dnn_layers_min, dnn_layers_max = 20,40
    dnn_units_min, dnn_units_max = 48,86
    active_func_ss = ['sigmoid', 'tanh']
    optimizer_ss = ['SGD','adam']
    lr_min, lr_max = 0.001, 0.01
    momentum_min, momentum_max = 0.01,0.1
    weight_decay_min, weight_decay_max = 0.01,0.1

    #Passing the values to the hp functions(To create the combinations)
    active_func = hp.Choice('activation', active_func_ss)
    active_func2 = hp.Choice('activation2', active_func_ss)
    optimizer = hp.Choice('optimizer', optimizer_ss)
    lr = hp.Float('learning rate', min_value=lr_min, max_value=lr_max, sampling='linear')
    momentum_val = hp.Float('momentum',min_value=momentum_min,max_value=momentum_max, sampling='linear')
    weight_decay_val = hp.Float('weight decay', weight_decay_min, weight_decay_max, sampling='linear')

    #Neural Network architecture
    ############################
    inputs = keras.Input(shape=(12,))
    #Creating the NN Architecture
    dnn_units = hp.Int(f"0_units", min_value=dnn_units_min, max_value=dnn_units_max)
    #first layer connection
    dense = keras.layers.Dense(units=dnn_units, activation=active_func,kernel_initializer=keras.initializers.RandomNormal(mean=0.001,stddev=0.001),
    bias_initializer=keras.initializers.Zeros())
    dense = dense(inputs)
    #Next hidden layers1
    for layer_i in range(hp.Int("n_layers", dnn_layers_min, dnn_layers_max) - 1):
        dnn_units_alt = hp.Int(f"{layer_i}_1_units",dnn_units_min, dnn_units_max)
        dense = keras.layers.Dense(units=dnn_units_alt, activation=active_func2,kernel_initializer=keras.initializers.RandomNormal(mean=0.001,stddev=0.001),
    bias_initializer=keras.initializers.Zeros())(dense)
    #Output layer
    outputs = layers.Dense(12,activation='softmax')(dense)
    model = keras.Model(inputs=inputs, outputs=outputs)
    if optimizer == "adam":
        optimizer = keras.optimizers.Adam(learning_rate=lr)
    elif optimizer == "SGD":
        optimizer = keras.optimizers.SGD(learning_rate=lr,momentum=momentum_val,weight_decay=weight_decay_val)
    else:
        raise("Not supported optimizer")
    # compile model
    model.compile(optimizer=optimizer,
                  loss=keras.losses.CategoricalCrossentropy(),
                  metrics=[keras.metrics.CategoricalAccuracy()])#categorical accuracy, top k categorical class, 
    #categorical cross entropy, Classification metrics based on True/False positives & negatives
    
    #TRY TO CHANGE THE METRICS OF THE SEARCH, PROBABLY ACCURACY IS NOT THE BEST THE RESULTS COULD BE SPURIOUS IN THIS WAY

    return model
#Tuner for the search
def build_tuner(model, hpo_method, objective, dir_name):
    #LETS TEST HYPERBAND AND BAYESIAN INSTEAD OF RANDOMSEARCH
    if hpo_method == "RandomSearch":
        tuner = RandomSearch(model, objective=objective, max_trials=trials_to_use, executions_per_trial=1,
                               project_name=hpo_method, directory=dir_name)
    elif hpo_method == "Hyperband":
        tuner = Hyperband(model, objective=objective, max_epochs=2, executions_per_trial=1,
                            project_name=hpo_method,directory=dir_name)
    elif hpo_method == "BayesianOptimization":
        tuner = BayesianOptimization(model, objective=objective, max_trials=trials_to_use, executions_per_trial=1,
                                       project_name=hpo_method,directory=dir_name)
    return tuner
#Params for the tuner  
obj = kerastuner.Objective('categorical_accuracy', direction='max')
dir_name = f"src/NN/Trials/Secondpass"
randomsearch_tuner = build_tuner(build_model, tuner, obj, dir_name)
randomsearch_tuner.search(x_train,y_train,
             epochs=epochs_to_use,#EPOCHS TO USE IN THE GRIDSEARCH
             validation_data=(x_test,y_test),verbose=0)
#Showing and evaluating the best models
for i in range(models_to_pick):
    print('===================================================================')
    print(f'Model_{i}_best_hyperparams')
    best_hyperparameters = randomsearch_tuner.get_best_hyperparameters(models_to_pick)[i]
    # Write the JSON object to a file
    with open(f'src/NN/Hyperparams/json/bayesian/model_{i}.json', 'w') as f:
        json.dump(best_hyperparameters.values, f)
    print(best_hyperparameters.values)
#Showing and saving the N best models obtained from the search
n_best_models = randomsearch_tuner.get_best_models(num_models=models_to_pick)
for i in range(models_to_pick):
    model_structure = n_best_models[i].to_json()
    # Write the JSON object to a file
    with open(f'src/NN/Models/json/bayesian/model_{i}.json', 'w') as f:
        json.dump(model_structure, f)
    print(f'model_{i}')
    print(n_best_models[i].summary())                    # best-model summary
#Showing and saving the N best models obtained from the search
for i in range(models_to_pick):
    best_hyperparameters = randomsearch_tuner.get_best_hyperparameters(models_to_pick)[i]
    model = randomsearch_tuner.hypermodel.build(best_hyperparameters)
    model.save(f'src/NN/Models/keras/bayesian/model_{i}.keras')

    model.save_weights(f'src/NN/Models/compiler/weights_{i}.h5')
    symbolic_weights = getattr(model.optimizer, 'weights')
    weight_values = keras.batch_get_value(symbolic_weights)
    with open(f'src/NN/Models/compiler/optimizer_{i}.pkl', 'wb') as f:
        pickle.dump(weight_values, f)
    print(f'Model{i}_best_performing')
    
print('DONE')


