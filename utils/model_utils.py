"""  
Model building utilities for Progressive GAN Cat Generator  
"""  
from models.generators import (  
    build_4x4_generator, build_8x8_generator, build_16x16_generator,  
    build_32x32_generator, build_64x64_generator, build_128x128_generator,  
    build_256x256_generator, build_512x512_generator  
)  
from models.discriminators import (  
    build_4x4_discriminator, build_8x8_discriminator, build_16x16_discriminator,  
    build_32x32_discriminator, build_64x64_discriminator, build_128x128_discriminator,  
    build_256x256_discriminator, build_512x512_discriminator  
)  
  
  
def model_builder(target_resolution):  
    """  
    Helper function to build generator and discriminator models for given resolution  
      
    Args:  
        target_resolution: Target image resolution (4, 8, 16, 32, 64, 128, 256, 512)  
          
    Returns:  
        Tuple of (generator, discriminator) models  
          
    Raises:  
        ValueError: If target resolution is not supported  
    """  
    generator = None  
    discriminator = None  
      
    if target_resolution == 4:  
        generator = build_4x4_generator()  
        discriminator = build_4x4_discriminator()  
    elif target_resolution == 8:  
        generator = build_8x8_generator()  
        discriminator = build_8x8_discriminator()  
    elif target_resolution == 16:  
        generator = build_16x16_generator()  
        discriminator = build_16x16_discriminator()  
    elif target_resolution == 32:  
        generator = build_32x32_generator()  
        discriminator = build_32x32_discriminator()  
    elif target_resolution == 64:  
        generator = build_64x64_generator()  
        discriminator = build_64x64_discriminator()  
    elif target_resolution == 128:  
        generator = build_128x128_generator()  
        discriminator = build_128x128_discriminator()  
    elif target_resolution == 256:  
        generator = build_256x256_generator()  
        discriminator = build_256x256_discriminator()  
    elif target_resolution == 512:  
        generator = build_512x512_generator()  
        discriminator = build_512x512_discriminator()  
    else:  
        raise ValueError(f"Target resolution {target_resolution} is not supported. "  
                        f"Supported resolutions: [4, 8, 16, 32, 64, 128, 256, 512]")  
      
    return generator, discriminator  
  
  
def load_generator_model(resolution, model_path):  
    """  
    Load a trained generator model for specific resolution  
      
    Args:  
        resolution: Image resolution  
        model_path: Path to model weights file  
          
    Returns:  
        Loaded generator model  
    """  
    generator, _ = model_builder(resolution)  
    generator.load_weights(model_path)  
    return generator  
  
  
def get_model_summary(resolution):  
    """  
    Get model summaries for given resolution  
      
    Args:  
        resolution: Target resolution  
          
    Returns:  
        Tuple of (generator_summary, discriminator_summary)  
    """  
    generator, discriminator = model_builder(resolution)  
    return generator.summary(), discriminator.summary()