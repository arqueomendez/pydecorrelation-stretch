"""
Basic usage examples for PyDecorrelation Stretch.

Demonstrates the main functionality and typical workflows.

Inspirado y basado en el plugin DStretch original de Jon Harman (ImageJ).

Autor principal: Víctor Méndez
"""

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from pydecorrelation_stretch import DecorrelationStretch, list_available_colorspaces
from pydecorrelation_stretch.decorrelation import process_image


def example_basic_processing(output_dir: Path):
    """Basic image processing example."""
    print("=== Basic DStretch Processing ===")

    # Create or load a test image
    # For this example, we'll create a synthetic image
    test_image = create_test_image(output_dir)

    # Initialize DStretch
    dstretch = DecorrelationStretch()

    # Process with default parameters
    result = dstretch.process(test_image, colorspace="YDS", scale=15.0)

    print(f"Processed image shape: {result.processed_image.shape}")
    print(f"Colorspace used: {result.colorspace}")
    print(f"Scale factor: {result.scale}")

    # Save result
    result_pil = Image.fromarray(result.processed_image)
    output_path = output_dir / "example_output_yds.jpg"
    result_pil.save(output_path)
    print(f"Saved: {output_path}")

    return result


def example_colorspace_comparison(output_dir: Path):
    """Compare different colorspaces on the same image."""
    print("\n=== Colorspace Comparison ===")

    test_image = create_test_image(output_dir)
    dstretch = DecorrelationStretch()

    # Get available colorspaces
    available = list_available_colorspaces()
    print(f"Available colorspaces: {available}")

    # Process with different colorspaces
    colorspaces_to_test = ["RGB", "LAB", "YDS", "CRGB", "LDS", "LRE"]

    for cs in colorspaces_to_test:
        if cs in available:
            result = dstretch.process(test_image, colorspace=cs, scale=20.0)

            # Save result
            result_pil = Image.fromarray(result.processed_image)
            output_path = output_dir / f"example_output_{cs.lower()}.jpg"
            result_pil.save(output_path)

            print(f"Processed with {cs}: saved {output_path}")


def example_scale_variation(output_dir: Path):
    """Demonstrate effect of different scale values."""
    print("\n=== Scale Variation Example ===")

    test_image = create_test_image(output_dir)
    dstretch = DecorrelationStretch()

    scale_values = [5, 15, 30, 50, 80]

    for scale in scale_values:
        result = dstretch.process(test_image, colorspace="YDS", scale=float(scale))

        # Save result
        result_pil = Image.fromarray(result.processed_image)
        output_path = output_dir / f"example_scale_{scale}.jpg"
        result_pil.save(output_path)

        print(f"Scale {scale}: saved {output_path}")


def example_convenience_function(output_dir: Path):
    """Example of the process_image convenience function on an ndarray."""
    print("\n=== Convenience Function Example ===")

    test_image = create_test_image(output_dir)

    # process_image takes an ndarray and returns the enhanced ndarray
    enhanced = process_image(test_image, colorspace="CRGB", scale=25.0)
    assert isinstance(enhanced, np.ndarray), "process_image must return an ndarray"
    assert enhanced.shape == test_image.shape, "shape must be preserved"

    output_path = output_dir / "example_process_image.jpg"
    Image.fromarray(enhanced).save(output_path)
    print(f"Saved: {output_path}")


def create_test_image(output_dir: Path):
    """Create a synthetic test image with some color variation."""
    # Create an image with different colored regions
    image = np.zeros((200, 200, 3), dtype=np.uint8)

    # Background
    image[:, :] = [120, 100, 80]  # Brownish background (like rock)

    # Add some "pigment" areas
    # Red area (simulating red pigment)
    image[50:100, 50:100] = [150, 80, 70]

    # Yellow area (simulating yellow pigment)
    image[120:170, 50:100] = [140, 130, 80]

    # Black area (simulating black pigment)
    image[50:100, 120:170] = [60, 50, 40]

    # Add some noise to make it more realistic
    noise = np.random.normal(0, 10, image.shape)
    image = np.clip(image.astype(float) + noise, 0, 255).astype(np.uint8)

    # Save test image
    output_path = output_dir / "synthetic_test_image.jpg"
    Image.fromarray(image).save(output_path)
    print(f"Created synthetic test image: {output_path}")

    return image


def example_advanced_usage(output_dir: Path):
    """Advanced usage with selection masks and custom parameters."""
    print("\n=== Advanced Usage Example ===")

    test_image = create_test_image(output_dir)
    dstretch = DecorrelationStretch()

    # Create a selection mask (only analyze part of the image)
    mask = np.zeros((200, 200), dtype=bool)
    mask[60:90, 60:90] = True  # Only analyze the red pigment area

    # Process using selection mask
    result = dstretch.process(
        test_image,
        colorspace="LRE",  # Good for reds
        scale=35.0,
        selection_mask=mask,
    )

    # Save result
    result_pil = Image.fromarray(result.processed_image)
    output_path = output_dir / "example_advanced_selection.jpg"
    result_pil.save(output_path)

    print("Advanced processing with selection mask completed")
    print(f"Saved: {output_path}")

    # Reset to original
    original = dstretch.reset_to_original()
    if original is not None:
        original_pil = Image.fromarray(original)
        output_path = output_dir / "example_reset_original.jpg"
        original_pil.save(output_path)
        print(f"Reset to original: {output_path}")


if __name__ == "__main__":
    print("PyDecorrelation Stretch - Usage Examples")
    print("=" * 40)

    # Write all outputs to a temp directory instead of polluting the CWD
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        # Run all examples
        example_basic_processing(out)
        example_colorspace_comparison(out)
        example_scale_variation(out)
        example_convenience_function(out)
        example_advanced_usage(out)

    print("\n" + "=" * 40)
    print("All examples completed!")
