import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

def visualize_preprocessing(image_path, target_size=(128, 128), green_hsv_range=((36, 25, 25), (86, 255, 255))):
    """
    Visualize each step of the preprocessing pipeline to extract elevation profiles.
    
    Args:
        image_path (str): Path to the cycling profile image
        target_size (tuple): Size to resize the image to
    """
    # Load and resize image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")
    
    original = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB for display
    img = cv2.resize(img, target_size)
    resized = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Convert to HSV for better color segmentation
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Focus only on green parts of the elevation profile
    # Use the provided HSV range for green
    lower_green, upper_green = green_hsv_range
    mask_green = cv2.inRange(hsv, lower_green, upper_green)  # Green mask
    
    # Use only the green mask (no grey mask)
    combined_mask = mask_green
    
    # Apply mask to original image
    imask = combined_mask > 0
    extracted = np.zeros_like(img, np.uint8)
    extracted[imask] = img[imask]
    extracted_rgb = cv2.cvtColor(extracted, cv2.COLOR_BGR2RGB)
    
    # Convert to grayscale
    gray = cv2.cvtColor(extracted, cv2.COLOR_BGR2GRAY)
    
    # Apply thresholding to create binary image
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    
    # Create visualization
    plt.figure(figsize=(15, 10))
    gs = GridSpec(3, 3, figure=plt.gcf())
    
    # Original image
    ax1 = plt.subplot(gs[0, :])
    ax1.imshow(original)
    ax1.set_title('Original Image')
    ax1.axis('off')
    
    # Resized image
    ax2 = plt.subplot(gs[1, 0])
    ax2.imshow(resized)
    ax2.set_title('Resized Image')
    ax2.axis('off')
    
    # Green mask
    ax3 = plt.subplot(gs[1, 1])
    ax3.imshow(mask_green, cmap='gray')
    ax3.set_title('Green Mask')
    ax3.axis('off')
    
    # HSV Color Space
    ax4 = plt.subplot(gs[1, 2])
    ax4.imshow(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
    ax4.set_title('HSV Color Space')
    ax4.axis('off')
    
    # Combined mask
    ax5 = plt.subplot(gs[2, 0])
    ax5.imshow(combined_mask, cmap='gray')
    ax5.set_title('Combined Mask')
    ax5.axis('off')
    
    # Extracted profile
    ax6 = plt.subplot(gs[2, 1])
    ax6.imshow(extracted_rgb)
    ax6.set_title('Extracted Profile')
    ax6.axis('off')
    
    # Binary image
    ax7 = plt.subplot(gs[2, 2])
    ax7.imshow(binary, cmap='gray')
    ax7.set_title('Binary Image (Final)')
    ax7.axis('off')
    
    plt.tight_layout()
    plt.savefig('preprocessing_visualization.png', dpi=300)
    plt.show()
    
    return binary / 255.0  # Return normalized image

# Example usage
if __name__ == "__main__":
    # Path to your cycling profile image
    image_path = 'raw_data/img/profiles/adriatica-ionica-race_2022_stage-5.jpg'
    
    # You can adjust the HSV range for green detection
    # Format is ((hue_min, saturation_min, value_min), (hue_max, saturation_max, value_max))
    # Standard green range
    standard_green = ((36, 25, 25), (86, 255, 255))
    
    # For lighter greens (like those in cycling profiles)
    light_green = ((36, 25, 25), (100, 255, 255))
    
    # For more specific shades (might need adjustment based on your specific images)
    cycling_profile_green = ((40, 20, 50), (90, 255, 255))
    
    # Visualize preprocessing steps with your preferred green range
    try:
        processed_image = visualize_preprocessing(
            image_path, 
            target_size=(128, 128),
            green_hsv_range=cycling_profile_green
        )
        print("Preprocessing visualization complete!")
    except Exception as e:
        print(f"Error: {e}")