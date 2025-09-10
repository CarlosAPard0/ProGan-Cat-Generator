"""  
Inference utilities for Progressive GAN Cat Generator  
"""  
import os  
import numpy as np  
import matplotlib.pyplot as plt  
import tensorflow as tf  
from config.settings import NOISE_DIM, MODEL_PATH  
from utils.model_utils import model_builder  
  
  
class ProgressiveGANInference:  
    """  
    Progressive GAN inference manager for image generation  
    """  
      
    def __init__(self, resolution=128, model_path=None):  
        """  
        Initialize inference manager  
          
        Args:  
            resolution: Target image resolution  
            model_path: Path to generator weights (auto-generated if None)  
        """  
        self.resolution = resolution  
        self.model_path = model_path or os.path.join(MODEL_PATH, f'{resolution}x{resolution}_generator.h5')  
          
        # Load generator model  
        self.generator, _ = model_builder(resolution)  
        if os.path.exists(self.model_path):  
            self.generator.load_weights(self.model_path)  
            print(f"Generator loaded from {self.model_path}")  
        else:  
            raise FileNotFoundError(f"Model weights not found at {self.model_path}")  
      
    def generate_noise(self, batch_size=1, seed=None):  
        """  
        Generate random noise vectors  
          
        Args:  
            batch_size: Number of noise vectors to generate  
            seed: Random seed for reproducibility  
              
        Returns:  
            Noise tensor of shape [batch_size, NOISE_DIM]  
        """  
        if seed is not None:  
            tf.random.set_seed(seed)  
        return tf.random.normal([batch_size, NOISE_DIM])  
      
    def generate_images(self, noise=None, batch_size=1, alpha=1.0, seed=None):  
        """  
        Generate images from noise vectors  
          
        Args:  
            noise: Input noise tensor (generated if None)  
            batch_size: Number of images to generate (if noise is None)  
            alpha: Alpha value for progressive training (1.0 for stable generation)  
            seed: Random seed for noise generation  
              
        Returns:  
            Generated images tensor  
        """  
        if noise is None:  
            noise = self.generate_noise(batch_size, seed)  
        else:  
            batch_size = noise.shape[0]  
          
        alpha_tensor = tf.ones([batch_size, 1]) * alpha  
          
        # Generate images  
        with tf.device('/GPU:0' if tf.config.list_physical_devices('GPU') else '/CPU:0'):  
            generated_images = self.generator.predict([noise, alpha_tensor], verbose=0)  
          
        return generated_images  
      
    def generate_and_save_batch(self, num_images, output_dir='generated_images',   
                               batch_size=64, prefix='generated_image'):  
        """  
        Generate and save a batch of images  
          
        Args:  
            num_images: Total number of images to generate  
            output_dir: Output directory for saved images  
            batch_size: Batch size for generation  
            prefix: Filename prefix for saved images  
        """  
        if not os.path.exists(output_dir):  
            os.makedirs(output_dir)  
          
        all_images = []  
          
        for i in range(0, num_images, batch_size):  
            current_batch_size = min(batch_size, num_images - i)  
              
            # Generate batch  
            noise = self.generate_noise(current_batch_size)  
            predictions = self.generate_images(noise)  
              
            all_images.append(predictions)  
            print(f"Generated batch {i//batch_size + 1}/{(num_images-1)//batch_size + 1}")  
          
        # Concatenate all batches  
        all_predictions = np.concatenate(all_images, axis=0)  
          
        # Normalize and save images  
        normalized_images = np.clip(all_predictions * 0.5 + 0.5, 0, 1)  
          
        for i in range(num_images):  
            filename = f'{prefix}_{i:05d}.png'  
            filepath = os.path.join(output_dir, filename)  
            plt.imsave(filepath, normalized_images[i])  
          
        print(f"Successfully generated {num_images} images in {output_dir}")  
        return normalized_images  
      
    def generate_grid(self, num_images=9, grid_size=(3, 3), figsize=(9, 9),   
                     save_path=None, show=True, seed=None):  
        """  
        Generate and display a grid of images  
          
        Args:  
            num_images: Number of images to generate  
            grid_size: Grid dimensions (rows, cols)  
            figsize: Figure size for matplotlib  
            save_path: Path to save the grid image  
            show: Whether to display the grid  
            seed: Random seed for reproducibility  
              
        Returns:  
            Generated images array  
        """  
        # Generate images  
        noise = self.generate_noise(num_images, seed)  
        predictions = self.generate_images(noise)  
          
        # Normalize images  
        normalized_images = np.clip(predictions * 0.5 + 0.5, 0, 1)  
          
        # Create grid  
        fig = plt.figure(figsize=figsize)  
        fig.suptitle(f'Generated Images - {self.resolution}x{self.resolution}', fontsize=16)  
          
        for i in range(min(num_images, grid_size[0] * grid_size[1])):  
            ax = fig.add_subplot(grid_size[0], grid_size[1], i + 1)  
            ax.set_xticks([])  
            ax.set_yticks([])  
            ax.imshow(normalized_images[i])  
          
        if save_path:  
            plt.savefig(save_path, bbox_inches='tight', dpi=150)  
            print(f"Grid saved to {save_path}")  
          
        if show:  
            plt.show()  
        else:  
            plt.close(fig)  
          
        return normalized_images  
  
  
def test_all_resolutions(resolutions=[4, 8, 16, 32, 64, 128, 256], num_images=9):  
    """  
    Test image generation for all available resolutions  
      
    Args:  
        resolutions: List of resolutions to test  
        num_images: Number of images to generate per resolution  
    """  
    test_noise = tf.random.normal([num_images, NOISE_DIM])  
      
    for resolution in resolutions:  
        model_path = os.path.join(MODEL_PATH, f'{resolution}x{resolution}_generator.h5')  
          
        if os.path.exists(model_path):  
            print(f"Testing resolution {resolution}x{resolution}")  
              
            try:  
                inference = ProgressiveGANInference(resolution, model_path)  
                inference.generate_grid(  
                    num_images=num_images,  
                    save_path=f'test_grid_{resolution}x{resolution}.png',  
                    show=True,  
                    seed=0  
                )  
            except Exception as e:  
                print(f"Error testing {resolution}x{resolution}: {e}")  
        else:  
            print(f"Skipping resolution {resolution}x{resolution} - model weights not found")  
  
  
def main():  
    """Main inference function for testing"""  
    # Test 128x128 generation  
    inference = ProgressiveGANInference(resolution=128)  
      
    # Generate a grid of images  
    inference.generate_grid(num_images=9, save_path='sample_grid.png')  
      
    # Generate batch of images  
    inference.generate_and_save_batch(num_images=100, batch_size=32)  
  
  
if __name__ == "__main__":  
    main()