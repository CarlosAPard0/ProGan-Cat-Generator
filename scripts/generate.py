"""  
Main image generation script for Progressive GAN Cat Generator  
"""  
import os  
import sys  
import argparse  
import tensorflow as tf  
  
# Add project root to path for imports  
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  
  
from config.settings import NOISE_DIM, MODEL_PATH, setup_gpu  
from utils.inference import ProgressiveGANInference  
  
  
def parse_arguments():  
    """Parse command line arguments"""  
    parser = argparse.ArgumentParser(description='Generate images with Progressive GAN Cat Generator')  
      
    parser.add_argument('--resolution', type=int, default=128,  
                       choices=[4, 8, 16, 32, 64, 128, 256, 512],  
                       help='Image resolution to generate (default: 128)')  
      
    parser.add_argument('--num_images', type=int, default=100,  
                       help='Number of images to generate (default: 100)')  
      
    parser.add_argument('--batch_size', type=int, default=64,  
                       help='Batch size for generation (default: 64)')  
      
    parser.add_argument('--output_dir', type=str, default='generated_images',  
                       help='Output directory for generated images (default: generated_images)')  
      
    parser.add_argument('--model_path', type=str, default=None,  
                       help='Path to generator model weights (auto-detected if not specified)')  
      
    parser.add_argument('--grid_only', action='store_true',  
                       help='Generate only a 3x3 grid preview instead of batch')  
      
    parser.add_argument('--seed', type=int, default=None,  
                       help='Random seed for reproducible generation')  
      
    parser.add_argument('--gpu_id', type=int, default=0,  
                       help='GPU ID to use for generation (default: 0)')  
      
    return parser.parse_args()  
  
  
def setup_tensorflow(gpu_id=0):  
    """Setup TensorFlow configuration for inference"""  
    # List available GPUs  
    gpus = setup_gpu()  
    print(f"Available GPUs: {len(gpus)}")  
      
    if gpus:  
        try:  
            # Use specific GPU  
            tf.config.experimental.set_visible_devices(gpus[gpu_id], 'GPU')  
            tf.config.experimental.set_memory_growth(gpus[gpu_id], True)  
            print(f"Using GPU {gpu_id}: {gpus[gpu_id]}")  
        except (RuntimeError, IndexError) as e:  
            print(f"Error setting up GPU {gpu_id}: {e}")  
            print("Falling back to CPU")  
    else:  
        print("No GPUs available, using CPU")  
  
  
def main():  
    """Main generation function"""  
    # Parse command line arguments  
    args = parse_arguments()  
      
    print("=" * 60)  
    print("Progressive GAN Cat Generator - Image Generation Script")  
    print("=" * 60)  
    print(f"Resolution: {args.resolution}x{args.resolution}")  
    print(f"Number of images: {args.num_images}")  
    print(f"Batch size: {args.batch_size}")  
    print(f"Output directory: {args.output_dir}")  
    print(f"Random seed: {args.seed}")  
    print("=" * 60)  
      
    # Setup TensorFlow  
    setup_tensorflow(args.gpu_id)  
      
    try:  
        # Determine model path  
        model_path = args.model_path  
        if model_path is None:  
            model_path = os.path.join(MODEL_PATH, f'{args.resolution}x{args.resolution}_generator.h5')  
          
        # Initialize inference manager  
        inference = ProgressiveGANInference(  
            resolution=args.resolution,  
            model_path=model_path  
        )  
          
        print(f"Model loaded successfully from: {model_path}")  
        print("-" * 60)  
          
        if args.grid_only:  
            # Generate only a preview grid  
            print("Generating 3x3 preview grid...")  
            grid_path = os.path.join(args.output_dir, f'preview_grid_{args.resolution}x{args.resolution}.png')  
              
            # Create output directory if it doesn't exist  
            os.makedirs(args.output_dir, exist_ok=True)  
              
            inference.generate_grid(  
                num_images=9,  
                grid_size=(3, 3),  
                figsize=(9, 9),  
                save_path=grid_path,  
                show=False,  
                seed=args.seed  
            )  
              
            print(f"Preview grid saved to: {grid_path}")  
        else:  
            # Generate batch of images  
            print(f"Generating {args.num_images} images...")  
              
            normalized_images = inference.generate_and_save_batch(  
                num_images=args.num_images,  
                output_dir=args.output_dir,  
                batch_size=args.batch_size,  
                prefix=f'cat_{args.resolution}x{args.resolution}'  
            )  
              
            # Also generate a preview grid  
            grid_path = os.path.join(args.output_dir, f'preview_grid_{args.resolution}x{args.resolution}.png')  
            inference.generate_grid(  
                num_images=9,  
                grid_size=(3, 3),  
                figsize=(9, 9),  
                save_path=grid_path,  
                show=False,  
                seed=args.seed  
            )  
              
            print(f"Preview grid saved to: {grid_path}")  
          
        print("\n" + "=" * 60)  
        print("Image generation completed successfully!")  
        print("=" * 60)  
          
    except FileNotFoundError as e:  
        print(f"\nError: Model weights not found - {e}")  
        print("Make sure you have trained the model for the specified resolution")  
        print(f"Expected model path: {model_path}")  
          
    except Exception as e:  
        print(f"\nError during generation: {e}")  
        print("Check the error log for more details")  
        raise  
  
  
if __name__ == "__main__":  
    main()