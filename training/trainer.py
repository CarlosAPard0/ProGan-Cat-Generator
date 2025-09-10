"""  
Progressive GAN Trainer class  
"""  
import os  
import time  
import math  
import numpy as np  
import tensorflow as tf  
from functools import partial  
  
from config.settings import (  
    EPOCHS, CURRENT_EPOCH, SAVE_EVERY_N_EPOCH, MODEL_PATH,   
    get_epochs_for_resolution, calculate_batch_size, get_dataset_path, NOISE_DIM  
)  
from data.dataset import create_progressive_dataset  
from data.preprocessing import preprocess_image  
from training.losses import wgan_gp_discriminator_loss, wgan_gp_generator_loss  
from training.utils import (  
    create_optimizers, generate_and_save_images, calculate_alpha_increment,  
    initialize_optimizers_with_dummy_step, load_model_weights  
)  
from utils.model_utils import model_builder  
  
  
class ProgressiveGANTrainer:  
    """  
    Progressive GAN training manager  
    """  
      
    def __init__(self, initial_image_size=4, start_epoch=CURRENT_EPOCH):  
        """  
        Initialize trainer  
          
        Args:  
            initial_image_size: Starting resolution  
            start_epoch: Starting epoch for resuming training  
        """  
        self.current_image_size = initial_image_size  
        self.current_epoch = start_epoch  
        self.iteration_count = 0  
        self.start_epoch_for_current_resolution = start_epoch  
          
        # Create initial models and optimizers  
        self.generator, self.discriminator = model_builder(self.current_image_size)  
        self.d_optimizer, self.g_optimizer = create_optimizers()  
          
        # Setup training data  
        self.setup_training_data()  
          
        # Load existing weights if available  
        load_model_weights(self.generator, self.discriminator, MODEL_PATH,   
                          self.current_image_size)  
          
        # Calculate training parameters  
        self.current_resolution_epochs = get_epochs_for_resolution(self.current_image_size)  
        self.training_steps = math.ceil(self.dataset_manager.get_dataset_size() /   
                                       calculate_batch_size(self.current_image_size))  
        self.alpha_increment = calculate_alpha_increment(self.current_resolution_epochs,   
                                                        self.training_steps)  
        self.alpha = min(1., (self.current_epoch - 1) % self.current_resolution_epochs *   
                        self.training_steps * self.alpha_increment)  
      
    def setup_training_data(self):  
        """Setup training dataset for current resolution"""  
        self.dataset_manager = create_progressive_dataset(self.current_image_size)  
        self.train_data = self.dataset_manager.create_dataset()  
      
    def train_step(self, real_images, alpha_tensor, current_batch_size):  
        """  
        Execute one training step  
          
        Args:  
            real_images: Batch of real images  
            alpha_tensor: Alpha tensor for progressive training  
            current_batch_size: Current batch size  
              
        Returns:  
            Tuple of (discriminator_loss, generator_loss)  
        """  
        # Train discriminator  
        d_loss = wgan_gp_discriminator_loss(  
            self.generator, self.discriminator, real_images, alpha_tensor, current_batch_size  
        )  
          
        # Apply discriminator gradients  
        with tf.GradientTape() as d_tape:  
            d_loss_for_grad = wgan_gp_discriminator_loss(  
                self.generator, self.discriminator, real_images, alpha_tensor, current_batch_size  
            )  
          
        d_gradients = d_tape.gradient(d_loss_for_grad, self.discriminator.trainable_variables)  
        self.d_optimizer.apply_gradients(zip(d_gradients, self.discriminator.trainable_variables))  
          
        # Train generator  
        g_loss = wgan_gp_generator_loss(  
            self.generator, self.discriminator, alpha_tensor, current_batch_size  
        )  
          
        # Apply generator gradients  
        with tf.GradientTape() as g_tape:  
            g_loss_for_grad = wgan_gp_generator_loss(  
                self.generator, self.discriminator, alpha_tensor, current_batch_size  
            )  
          
        g_gradients = g_tape.gradient(g_loss_for_grad, self.generator.trainable_variables)  
        self.g_optimizer.apply_gradients(zip(g_gradients, self.generator.trainable_variables))  
          
        return d_loss, g_loss  
      
    def train_epoch(self):  
        """Train for one epoch"""  
        start = time.time()  
        print(f'Start of epoch {self.current_epoch}')  
        print(f'Current alpha: {self.alpha:.6f}')  
        print(f'Current resolution: {self.current_image_size} x {self.current_image_size}')  
        print(f'Epochs for current resolution: {self.current_resolution_epochs}')  
        print(f'Epochs completed for current resolution: {self.current_epoch - self.start_epoch_for_current_resolution + 1}')  
          
        d_losses = []  
        g_losses = []  
          
        for step, image in enumerate(self.train_data):  
            current_batch_size = image.shape[0]  
            alpha_tensor = tf.constant(np.repeat(self.alpha, current_batch_size).reshape(current_batch_size, 1), dtype=tf.float32)  
              
            # Execute training step  
            d_loss, g_loss = self.train_step(image, alpha_tensor, current_batch_size)  
            d_losses.append(d_loss.numpy())  
            g_losses.append(g_loss.numpy())  
              
            # Update alpha  
            self.alpha = min(1., self.alpha + self.alpha_increment)  
              
            if step % 10 == 0:  
                print('.', end='')  
          
        # Save model and generate images  
        if self.current_epoch % SAVE_EVERY_N_EPOCH == 0:  
            self.save_models()  
            self.generate_sample_images(save=True)  
        else:  
            self.generate_sample_images(save=False)  
          
        self.iteration_count += 1  
          
        # Save periodic checkpoints  
        if self.iteration_count % 500 == 0:  
            self.save_checkpoint()  
          
        print(f'\nTime taken for epoch {self.current_epoch} is {time.time()-start:.2f} sec')  
        print(f'Epoch {self.current_epoch} - Avg D_loss: {np.mean(d_losses):.4f}, Avg G_loss: {np.mean(g_losses):.4f}')  
          
        # Check if resolution should be increased  
        epochs_completed_for_resolution = self.current_epoch - self.start_epoch_for_current_resolution + 1  
        if epochs_completed_for_resolution >= self.current_resolution_epochs:  
            self.increase_resolution()  
      
    def save_models(self):  
        """Save generator and discriminator weights"""  
        gen_path = os.path.join(MODEL_PATH, f'{self.current_image_size}x{self.current_image_size}_generator.h5')  
        disc_path = os.path.join(MODEL_PATH, f'{self.current_image_size}x{self.current_image_size}_discriminator.h5')  
          
        self.generator.save_weights(gen_path)  
        self.discriminator.save_weights(disc_path)  
        print(f'Saving model for epoch {self.current_epoch}')  
      
    def save_checkpoint(self):  
        """Save periodic checkpoint"""  
        gen_path = os.path.join(MODEL_PATH, f'{self.current_image_size}x{self.current_image_size}_generator_iter_{self.iteration_count}.h5')  
        disc_path = os.path.join(MODEL_PATH, f'{self.current_image_size}x{self.current_image_size}_discriminator_iter_{self.iteration_count}.h5')  
          
        self.generator.save_weights(gen_path)  
        self.discriminator.save_weights(disc_path)  
        print(f'Saving checkpoint at iteration {self.iteration_count}')  
      
    def generate_sample_images(self, save=True):  
        """Generate and optionally save sample images"""  
        num_examples = 9  
        sample_noise = tf.random.normal([num_examples, NOISE_DIM], seed=0)  
        sample_alpha = np.repeat(1, num_examples).reshape(num_examples, 1).astype(np.float32)  
          
        generate_and_save_images(  
            self.generator, self.current_epoch, [sample_noise, sample_alpha],   
            figure_size=(6, 6), subplot=(3, 3), save=save  
        )  
      
    def increase_resolution(self):  
        """Increase training resolution and rebuild models"""  
        print(f'Saving {self.current_image_size} x {self.current_image_size} model')  
        self.save_models()  
          
        # Reset alpha and update resolution  
        self.alpha = 0  
        previous_image_size = int(self.current_image_size)  
        self.current_image_size = int(self.current_image_size * 2)  
          
        if self.current_image_size > 256:  
            print('Resolution reached 256x256, finishing training')  
            return False  
          
        print(f'Creating {self.current_image_size} x {self.current_image_size} model')  
          
        # Update control variables for new resolution  
        self.start_epoch_for_current_resolution = self.current_epoch + 1  
        self.current_resolution_epochs = get_epochs_for_resolution(self.current_image_size)  
          
        # Rebuild models  
        self.generator, self.discriminator = model_builder(self.current_image_size)  
          
        # Initialize models with dummy forward pass  
        initialize_optimizers_with_dummy_step(  
            self.generator, self.discriminator, self.d_optimizer, self.g_optimizer,  
            calculate_batch_size(self.current_image_size)  
        )  
          
        # Load weights from previous resolution  
        load_model_weights(  
            self.generator, self.discriminator, MODEL_PATH,   
            self.current_image_size, previous_image_size  
        )  
          
        # Setup new dataset  
        print(f'Making {self.current_image_size} x {self.current_image_size} dataset')  
        self.setup_training_data()  
          
        # Recalculate training parameters  
        self.training_steps = math.ceil(self.dataset_manager.get_dataset_size() /   
                                       calculate_batch_size(self.current_image_size))  
        self.alpha_increment = calculate_alpha_increment(self.current_resolution_epochs,   
                                                        self.training_steps)  
          
        print(f'Start training {self.current_image_size} x {self.current_image_size} model for {self.current_resolution_epochs} epochs')  
        return True  
      
    def train(self):  
        """Main training loop"""  
        for epoch in range(self.current_epoch, EPOCHS + 1):  
            self.current_epoch = epoch  
            self.train_epoch()  
              
            # Check if resolution was increased and training should continue  
            if self.current_image_size > 256:  
                break  
          
        print('Training completed!')  
  
  
def main():  
    """Main training function"""  
    trainer = ProgressiveGANTrainer()  
    trainer.train()  
  
  
if __name__ == "__main__":  
    main()