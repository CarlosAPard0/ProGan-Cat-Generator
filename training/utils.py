"""  
Training utility functions for Progressive GAN Cat Generator  
"""  
import os  
import math  
import numpy as np  
import matplotlib.pyplot as plt  
import tensorflow as tf  
from tensorflow.keras import backend as K  
from tensorflow.keras.optimizers import Adam  
from config.settings import (  
    LR, BETA_1, BETA_2, EPSILON, MIN_LR, DECAY_FACTOR,   
    OUTPUT_PATH, NOISE_DIM  
)  
  
  
def learning_rate_decay(current_lr, decay_factor=DECAY_FACTOR):  
    """  
    Apply learning rate decay  
      
    Args:  
        current_lr: Current learning rate  
        decay_factor: Decay factor  
          
    Returns:  
        New learning rate  
    """  
    new_lr = max(current_lr / decay_factor, MIN_LR)  
    return new_lr  
  
  
def set_learning_rate(new_lr, d_optimizer, g_optimizer):  
    """  
    Set new learning rate to optimizers  
      
    Args:  
        new_lr: New learning rate value  
        d_optimizer: Discriminator optimizer  
        g_optimizer: Generator optimizer  
    """  
    K.set_value(d_optimizer.lr, new_lr)  
    K.set_value(g_optimizer.lr, new_lr)  
  
  
def create_optimizers(learning_rate=LR):  
    """  
    Create Adam optimizers for generator and discriminator  
      
    Args:  
        learning_rate: Initial learning rate  
          
    Returns:  
        Tuple of (discriminator_optimizer, generator_optimizer)  
    """  
    d_optimizer = Adam(learning_rate=learning_rate, beta_1=BETA_1, beta_2=BETA_2, epsilon=EPSILON)  
    g_optimizer = Adam(learning_rate=learning_rate, beta_1=BETA_1, beta_2=BETA_2, epsilon=EPSILON)  
    return d_optimizer, g_optimizer  
  
  
def generate_and_save_images(model, epoch, test_input, figure_size=(12, 6),   
                           subplot=(3, 6), save=True, is_flatten=False):  
    """  
    Generate and save sample images  
      
    Args:  
        model: Generator model  
        epoch: Current epoch number  
        test_input: Test noise and alpha inputs  
        figure_size: Figure size for matplotlib  
        subplot: Subplot configuration  
        save: Whether to save the image  
        is_flatten: Whether input is flattened  
    """  
    predictions = model.predict(test_input)  
    fig = plt.figure(figsize=figure_size)  
      
    for i in range(predictions.shape[0]):  
        axs = plt.subplot(subplot[0], subplot[1], i+1)  
        plt.imshow(predictions[i] * 0.5 + 0.5)  
        plt.axis('off')  
      
    if save:  
        plt.savefig(os.path.join(OUTPUT_PATH,   
                                f'{predictions.shape[1]}x{predictions.shape[2]}_image_at_epoch_{epoch:04d}.png'))  
    plt.show()  
    plt.close(fig)  
  
  
def calculate_alpha_increment(current_resolution_epochs, training_steps):  
    """  
    Calculate alpha increment for progressive training  
      
    Args:  
        current_resolution_epochs: Number of epochs for current resolution  
        training_steps: Training steps per epoch  
          
    Returns:  
        Alpha increment value  
    """  
    return 1. / (current_resolution_epochs / 2 * training_steps)  
  
  
def initialize_optimizers_with_dummy_step(generator, discriminator, d_optimizer, g_optimizer, batch_size):  
    """  
    Initialize optimizers with a dummy training step  
      
    Args:  
        generator: Generator model  
        discriminator: Discriminator model  
        d_optimizer: Discriminator optimizer  
        g_optimizer: Generator optimizer  
        batch_size: Batch size for dummy step  
    """  
    dummy_noise = tf.random.normal([batch_size, NOISE_DIM])  
    dummy_alpha = tf.ones([batch_size, 1])  
      
    with tf.GradientTape(persistent=True) as tape:  
        fake_image = generator([dummy_noise, dummy_alpha], training=True)  
        fake_pred = discriminator([fake_image, dummy_alpha], training=True)  
        dummy_loss = tf.reduce_mean(fake_pred)  
          
    # Apply gradients for discriminator  
    dummy_gradients = tape.gradient(dummy_loss, discriminator.trainable_variables)  
    d_optimizer.apply_gradients(zip(dummy_gradients, discriminator.trainable_variables))  
      
    # Apply gradients for generator  
    dummy_gradients = tape.gradient(dummy_loss, generator.trainable_variables)  
    g_optimizer.apply_gradients(zip(dummy_gradients, generator.trainable_variables))  
      
    del tape  
  
  
def load_model_weights(generator, discriminator, model_path, image_size, previous_image_size=None):  
    """  
    Load model weights for current and previous resolutions  
      
    Args:  
        generator: Generator model  
        discriminator: Discriminator model  
        model_path: Path to model directory  
        image_size: Current image size  
        previous_image_size: Previous image size (for progressive loading)  
    """  
    # Load previous resolution weights if available  
    if previous_image_size and previous_image_size > 0:  
        prev_gen_path = os.path.join(model_path, f'{previous_image_size}x{previous_image_size}_generator.h5')  
        prev_disc_path = os.path.join(model_path, f'{previous_image_size}x{previous_image_size}_discriminator.h5')  
          
        if os.path.isfile(prev_gen_path):  
            generator.load_weights(prev_gen_path, by_name=True)  
            print(f"Generator loaded from {previous_image_size}x{previous_image_size}")  
          
        if os.path.isfile(prev_disc_path):  
            discriminator.load_weights(prev_disc_path, by_name=True)  
            print(f"Discriminator loaded from {previous_image_size}x{previous_image_size}")  
      
    # Load current resolution weights if resuming training  
    current_gen_path = os.path.join(model_path, f'{image_size}x{image_size}_generator.h5')  
    current_disc_path = os.path.join(model_path, f'{image_size}x{image_size}_discriminator.h5')  
      
    if os.path.isfile(current_gen_path):  
        generator.load_weights(current_gen_path, by_name=False)  
        print(f"Generator resumed from {image_size}x{image_size}")  
      
    if os.path.isfile(current_disc_path):  
        discriminator.load_weights(current_disc_path, by_name=False)  
        print(f"Discriminator resumed from {image_size}x{image_size}")