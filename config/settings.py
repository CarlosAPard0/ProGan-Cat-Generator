"""  
Centralized configuration for Progressive GAN Cat Generator  
"""  
import os  
import tensorflow as tf  
  
# =============================================================================  
# MODEL CONFIGURATION  
# =============================================================================  
  
# Model dimensions and architecture  
NOISE_DIM = 512  
IMAGE_SIZE = 128  # Initial resolution  
BATCH_SIZE = 16  
MODEL_NAME = 'PGGAN'  
  
# =============================================================================  
# TRAINING CONFIGURATION  
# =============================================================================  
  
# Training epochs  
EPOCHS = 1500  
CURRENT_EPOCH = 528  # Starting epoch for resuming training  
  
# Save frequency  
SAVE_EVERY_N_EPOCH = 1  
  
# =============================================================================  
# OPTIMIZATION HYPERPARAMETERS  
# =============================================================================  
  
# Learning rate and decay  
LR = 1e-3  
MIN_LR = 0.000001  
DECAY_FACTOR = 1.00004  
  
# Adam optimizer parameters  
BETA_1 = 0.0  
BETA_2 = 0.99  
EPSILON = 1e-8  
  
# WGAN-GP gradient penalty coefficient  
LAMBDA = 10  
  
# =============================================================================  
# PATH CONFIGURATION  
# =============================================================================  
  
# Base directories  
OUTPUT_PATH = 'outputs'  
MODEL_PATH = 'models'  
TRAIN_LOGDIR = os.path.join("logs", "tensorflow", 'train_data')  
  
def get_dataset_path(image_size):  
    """Returns dataset path for given resolution"""  
    return f'dataset/dataset_gato_{image_size}'  
  
# =============================================================================  
# TENSORFLOW CONFIGURATION  
# =============================================================================  
  
# AutoTune for data pipeline optimization  
AUTOTUNE = tf.data.experimental.AUTOTUNE  
  
def setup_gpu():  
    """Configure and list available GPU devices"""  
    return tf.config.list_physical_devices('GPU')  
  
# =============================================================================  
# PROGRESSIVE RESOLUTION CONFIGURATION  
# =============================================================================  
  
# Supported resolutions for progressive training  
SUPPORTED_RESOLUTIONS = [4, 8, 16, 32, 64, 128, 256, 512]  
  
def calculate_batch_size(image_size):  
    """Calculate optimal batch size based on resolution"""  
    if image_size <= 32:  
        return 32  
    elif image_size <= 64:  
        return 16  
    elif image_size <= 128:  
        return 8  
    else:  
        return 4  
  
def get_epochs_for_resolution(image_size):  
    """Return number of epochs to train for each resolution"""  
    resolution_epochs = {  
        4: 35,  
        8: 55,  
        16: 83,  
        32: 121,  
        64: 177,  
        128: 257,  
        256: 377  
    }  
    return resolution_epochs.get(image_size, 40)  # 40 as fallback  
  
# =============================================================================  
# DIRECTORY INITIALIZATION  
# =============================================================================  
  
def create_directories():  
    """Create necessary directories if they don't exist"""  
    directories = [OUTPUT_PATH, MODEL_PATH, TRAIN_LOGDIR]  
    for directory in directories:  
        if not os.path.exists(directory):  
            os.makedirs(directory)