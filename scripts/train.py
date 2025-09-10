"""  
Main training script for Progressive GAN Cat Generator  
"""  
import os  
import sys  
import argparse  
import tensorflow as tf  
  
# Add project root to path for imports  
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  
  
from config.settings import (  
    EPOCHS, CURRENT_EPOCH, MODEL_PATH, OUTPUT_PATH,   
    create_directories, setup_gpu  
)  
from training.trainer import ProgressiveGANTrainer  
  
  
def parse_arguments():  
    """Parse command line arguments"""  
    parser = argparse.ArgumentParser(description='Train Progressive GAN Cat Generator')  
      
    parser.add_argument('--start_resolution', type=int, default=4,  
                       choices=[4, 8, 16, 32, 64, 128, 256],  
                       help='Starting resolution for training (default: 4)')  
      
    parser.add_argument('--start_epoch', type=int, default=CURRENT_EPOCH,  
                       help=f'Starting epoch for resuming training (default: {CURRENT_EPOCH})')  
      
    parser.add_argument('--max_epochs', type=int, default=EPOCHS,  
                       help=f'Maximum number of epochs (default: {EPOCHS})')  
      
    parser.add_argument('--resume', action='store_true',  
                       help='Resume training from existing checkpoints')  
      
    parser.add_argument('--gpu_id', type=int, default=0,  
                       help='GPU ID to use for training (default: 0)')  
      
    return parser.parse_args()  
  
  
def setup_tensorflow(gpu_id=0):  
    """Setup TensorFlow configuration"""  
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
    """Main training function"""  
    # Parse command line arguments  
    args = parse_arguments()  
      
    print("=" * 60)  
    print("Progressive GAN Cat Generator - Training Script")  
    print("=" * 60)  
    print(f"Starting resolution: {args.start_resolution}x{args.start_resolution}")  
    print(f"Starting epoch: {args.start_epoch}")  
    print(f"Maximum epochs: {args.max_epochs}")  
    print(f"Resume training: {args.resume}")  
    print("=" * 60)  
      
    # Setup TensorFlow  
    setup_tensorflow(args.gpu_id)  
      
    # Create necessary directories  
    create_directories()  
    print(f"Output directory: {OUTPUT_PATH}")  
    print(f"Model directory: {MODEL_PATH}")  
      
    try:  
        # Initialize trainer  
        trainer = ProgressiveGANTrainer(  
            initial_image_size=args.start_resolution,  
            start_epoch=args.start_epoch if args.resume else 1  
        )  
          
        # Update max epochs if specified  
        if args.max_epochs != EPOCHS:  
            from config import settings  
            settings.EPOCHS = args.max_epochs  
          
        print("\nStarting training...")  
        print("-" * 60)  
          
        # Start training  
        trainer.train()  
          
        print("\n" + "=" * 60)  
        print("Training completed successfully!")  
        print("=" * 60)  
          
    except KeyboardInterrupt:  
        print("\n" + "-" * 60)  
        print("Training interrupted by user")  
        print("Models have been saved at the last checkpoint")  
        print("-" * 60)  
          
    except Exception as e:  
        print(f"\nError during training: {e}")  
        print("Check the error log for more details")  
        raise  
  
  
if __name__ == "__main__":  
    main()