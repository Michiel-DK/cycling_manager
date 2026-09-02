import cv2
import numpy as np
import matplotlib.pyplot as plt
import re
import json
import os
from PIL import Image
import pytesseract

class SimpleElevationExtractor:
    def __init__(self, min_box_size=5, max_box_size=200):
        """
        Initialize a simplified extractor that only focuses on elevation (meters)
        
        Parameters:
        -----------
        min_box_size: Minimum size (width/height) of boxes to consider
        max_box_size: Maximum size (width/height) of boxes to consider
        """
        self.min_box_size = min_box_size
        self.max_box_size = max_box_size
        
    def load_image(self, image_path):
        """Load and prepare the profile image"""
        self.original_image = cv2.imread(image_path)
        if self.original_image is None:
            raise ValueError(f"Could not read image from {image_path}")
            
        self.gray_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)
        self.height, self.width = self.original_image.shape[:2]
        
        return self.original_image
    
    def detect_text_boxes(self):
        """Detect text boxes using multiple techniques"""
        # Apply adaptive thresholding
        binary_adaptive = cv2.adaptiveThreshold(
            self.gray_image, 
            255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 
            11, 
            2
        )
        
        # Also try Otsu's thresholding
        _, binary_otsu = cv2.threshold(
            self.gray_image, 
            0, 
            255, 
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        
        # Combine results
        binary = cv2.bitwise_or(binary_adaptive, binary_otsu)
        
        # Close small gaps within characters
        kernel_small = np.ones((2, 2), np.uint8)
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_small, iterations=1)
        
        # Dilate to connect characters
        kernel_dilate = np.ones((2, 1), np.uint8)
        dilated = cv2.dilate(closed, kernel_dilate, iterations=1)
        
        # Find connected components
        output = cv2.connectedComponentsWithStats(dilated, 4, cv2.CV_32S)
        (num_labels, _, stats, centroids) = output
        
        # Filter components by size
        text_boxes = []
        for i in range(1, num_labels):  # Skip background
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            
            # Lenient filtering
            if (self.min_box_size <= w <= self.max_box_size and 
                self.min_box_size <= h <= self.max_box_size and
                0.1 <= w/h <= 10.0 and
                area >= 25):
                text_boxes.append((x, y, w, h))
        
        # Try MSER detection - with correct parameter names
        try:
            mser = cv2.MSER_create(
                min_area=60,
                max_area=14400,
                delta=5,
                max_variation=0.5
            )
            
            # Detect regions
            regions, _ = mser.detectRegions(self.gray_image)
            
            # Convert regions to boxes
            for region in regions:
                x, y, w, h = cv2.boundingRect(region)
                
                if (self.min_box_size <= w <= self.max_box_size and 
                    self.min_box_size <= h <= self.max_box_size and
                    0.1 <= w/h <= 10.0):
                    text_boxes.append((x, y, w, h))
        except Exception as e:
            print(f"MSER error: {e}")
        
        # Store original text boxes
        self.original_text_boxes = text_boxes
        
        # Merge nearby boxes to handle cases where number and 'm' are separate
        merged_boxes = self.merge_nearby_boxes(horizontal_threshold=15, vertical_threshold=8)
        
        # Store merged boxes
        self.text_boxes = merged_boxes
        
        print(f"Original boxes: {len(self.original_text_boxes)}, After merging: {len(self.text_boxes)}")
        
        return self.text_boxes
    
    def merge_nearby_boxes(self, horizontal_threshold=10, vertical_threshold=5):
        """
        Merge text boxes that are close together horizontally
        This helps with cases where a number and its 'm' unit are detected as separate boxes
        """
        if not self.original_text_boxes:
            return []
            
        # Sort boxes by x-coordinate
        sorted_boxes = sorted(self.original_text_boxes, key=lambda box: box[0])
        
        # Merge process
        merged_boxes = [sorted_boxes[0]]
        
        for i in range(1, len(sorted_boxes)):
            current_box = sorted_boxes[i]
            previous_box = merged_boxes[-1]
            
            # Unpack coordinates
            prev_x, prev_y, prev_w, prev_h = previous_box
            curr_x, curr_y, curr_w, curr_h = current_box
            
            # Check if boxes are close horizontally and aligned vertically
            x_distance = curr_x - (prev_x + prev_w)
            y_overlap = (min(prev_y + prev_h, curr_y + curr_h) - 
                        max(prev_y, curr_y))
            
            # Merge if boxes are close horizontally and have vertical overlap
            if (x_distance <= horizontal_threshold and 
                abs(prev_y - curr_y) <= vertical_threshold and
                y_overlap > 0):
                
                # Create a new merged box
                new_x = prev_x
                new_y = min(prev_y, curr_y)
                new_w = (curr_x + curr_w) - prev_x
                new_h = max(prev_y + prev_h, curr_y + curr_h) - new_y
                
                # Replace the previous box with the merged box
                merged_boxes[-1] = (new_x, new_y, new_w, new_h)
            else:
                # Add as a new box
                merged_boxes.append(current_box)
        
        return merged_boxes
    
    def extract_elevations(self):
        """Extract elevation data from text boxes"""
        elevations = []
        padding = 5
        
        # OCR configurations
        configs = [
            '--oem 3 --psm 6 -c tessedit_char_whitelist="0123456789mM "',
            '--oem 3 --psm 7 -c tessedit_char_whitelist="0123456789mM "',
            '--oem 3 --psm 8 -c tessedit_char_whitelist="0123456789mM "'
        ]
        
        # First, process the merged boxes
        for x, y, w, h in self.text_boxes:
            # Add padding within image bounds
            x_pad = max(0, x - padding)
            y_pad = max(0, y - padding)
            w_pad = min(self.width - x_pad, w + 2*padding)
            h_pad = min(self.height - y_pad, h + 2*padding)
            
            # Extract region with padding
            roi = self.original_image[y_pad:y_pad+h_pad, x_pad:x_pad+w_pad]
            
            # Convert for OCR
            pil_img = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
            
            # Try OCR configs
            best_text = ""
            for config in configs:
                text = pytesseract.image_to_string(pil_img, config=config).strip()
                if text and len(text) > len(best_text):
                    best_text = text
            
            if not best_text:
                continue
                
            # Try with resized image for better recognition
            resized_img = cv2.resize(roi, (w_pad*2, h_pad*2), interpolation=cv2.INTER_CUBIC)
            pil_resized = Image.fromarray(cv2.cvtColor(resized_img, cv2.COLOR_BGR2RGB))
            
            for config in configs:
                text = pytesseract.image_to_string(pil_resized, config=config).strip()
                if text and len(text) > len(best_text):
                    best_text = text
            
            # Clean up text
            text = best_text
            text = re.sub(r'\s+', ' ', text).strip()
            text = text.replace('O', '0').replace('o', '0')
            text = text.replace('l', '1').replace('I', '1')
            
            try:
                # First, try standard pattern: number followed by 'm'
                meter_match = re.search(r'(\d+)\s*[mM]', text)
                
                if meter_match:
                    meters = meter_match.group(1)
                    # Validate elevation is in reasonable range
                    if meters.isdigit() and 1 <= int(meters) <= 3000:
                        # Filter out positions that are likely scale markers on y-axis
                        is_edge_marker = (x < 20 or x > self.width - 20) and (y > self.height / 2)
                        
                        if not is_edge_marker:
                            elevations.append({
                                'meters': meters,
                                'position': (x, y, w, h),
                                'center': (x + w//2, y + h//2),
                                'raw_text': text
                            })
                            continue
                
                # For merged boxes, also check if it's just a number
                # Since we may have merged a number box with something that's not 'm'
                if text.isdigit() and 1 <= int(text) <= 3000 and 40 <= x <= self.width - 40:
                    
                    # See if there's a separate 'm' character nearby
                    m_found = False
                    if hasattr(self, 'original_text_boxes'):
                        for ox, oy, ow, oh in self.original_text_boxes:
                            # Check right side of current box
                            if (abs(ox - (x + w)) < 20 and  # Horizontally adjacent
                                abs(oy - y) < 10):          # Vertically aligned
                                
                                # Extract this small region and check if it's 'm'
                                small_roi = self.original_image[oy:oy+oh, ox:ox+ow]
                                small_pil = Image.fromarray(cv2.cvtColor(small_roi, cv2.COLOR_BGR2RGB))
                                small_text = pytesseract.image_to_string(
                                    small_pil, 
                                    config='--oem 3 --psm 8 -c tessedit_char_whitelist="mM"'
                                ).strip()
                                
                                if small_text.lower() == 'm':
                                    m_found = True
                                    # Update the position to include the 'm'
                                    new_w = (ox + ow) - x
                                    elevations.append({
                                        'meters': text,
                                        'position': (x, y, new_w, h),
                                        'center': (x + new_w//2, y + h//2),
                                        'raw_text': text + 'm'
                                    })
                                    break
                    
                    # If we didn't find an 'm', but the number is in a reasonable position,
                    # it still might be an elevation with missed 'm'
                    if not m_found:
                        # Check if this is in a reasonable place for an elevation marker
                        # We want to avoid pure distance labels along the bottom
                        if y < self.height * 0.85:  # Not too close to bottom
                            elevations.append({
                                'meters': text,
                                'position': (x, y, w, h),
                                'center': (x + w//2, y + h//2),
                                'raw_text': text,
                                'confidence': 'low'  # Mark lower confidence
                            })
            except Exception as e:
                print(f"Regex error: {e}")
        
        # Remove duplicates
        self.elevations = self._remove_duplicates(elevations)
        return self.elevations
    
    def _remove_duplicates(self, elevations, overlap_threshold=40):
        """Remove duplicate elevations that are too close together"""
        if not elevations:
            return []
            
        # Group by similar positions
        position_groups = []
        
        for elevation in elevations:
            added = False
            for group in position_groups:
                # Check if this elevation belongs to an existing group
                for item in group:
                    # Calculate distance between centers
                    x1, y1 = elevation['center']
                    x2, y2 = item['center']
                    distance = ((x1-x2)**2 + (y1-y2)**2)**0.5
                    
                    # Also check if the values are similar
                    same_value = abs(int(elevation['meters']) - int(item['meters'])) <= 5
                    
                    if distance < overlap_threshold or (distance < 100 and same_value):
                        group.append(elevation)
                        added = True
                        break
                if added:
                    break
            
            if not added:
                # Create a new group
                position_groups.append([elevation])
        
        # From each group, select the best candidate
        filtered = []
        for group in position_groups:
            if len(group) == 1:
                filtered.append(group[0])
            else:
                # Prefer items with 'm' in the raw text
                m_items = [item for item in group if 'm' in item['raw_text'].lower()]
                if m_items:
                    # Among those with 'm', prefer cleaner text
                    best = min(m_items, key=lambda x: len(x['raw_text']))
                    filtered.append(best)
                else:
                    # If none have 'm', use the one with cleaner text
                    best = min(group, key=lambda x: len(x['raw_text']))
                    filtered.append(best)
        
        # Sort by x-coordinate for better visualization
        filtered.sort(key=lambda p: p['center'][0])
        
        return filtered
    
    def visualize_results(self, output_path='ocr_test/detected_elevations.jpg'):
        """Visualize the detected elevations"""
        # Ensure output directory exists
        output_dir = os.path.dirname(output_path)
        os.makedirs(output_dir, exist_ok=True)
        print(f"Saving visualization to directory: {output_dir}")
        
        debug_image = self.original_image.copy()
        
        # Draw all original text boxes in light gray
        if hasattr(self, 'original_text_boxes'):
            for x, y, w, h in self.original_text_boxes:
                cv2.rectangle(debug_image, (x, y), (x+w, y+h), (200, 200, 200), 1)
        
        # Draw all merged text boxes in darker gray
        for x, y, w, h in self.text_boxes:
            cv2.rectangle(debug_image, (x, y), (x+w, y+h), (150, 150, 150), 1)
        
        # Use distinct colors for different elevations
        colors = [
            (255, 0, 0),    # Red
            (0, 255, 0),    # Green
            (0, 0, 255),    # Blue
            (0, 255, 255),  # Yellow
            (255, 0, 255),  # Magenta
            (255, 255, 0),  # Cyan
            (128, 0, 0),    # Dark Red
            (0, 128, 0),    # Dark Green
            (0, 0, 128),    # Dark Blue
        ]
        
        # Draw the detected elevations
        for i, elevation in enumerate(self.elevations):
            x, y, w, h = elevation['position']
            color = colors[i % len(colors)]
            
            # Draw thicker box around detected elevations
            cv2.rectangle(debug_image, (x, y), (x+w, y+h), color, 2)
            
            # Draw label with elevation value
            label = f"{elevation['meters']}m"
            cv2.putText(debug_image, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Save the visualization directly with OpenCV first (as a backup)
        cv_output_path = output_path.replace('.jpg', '_cv.jpg')
        cv2.imwrite(cv_output_path, debug_image)
        print(f"OpenCV visualization saved to: {cv_output_path}")
        
        # Save with matplotlib for better quality
        try:
            plt.figure(figsize=(16, 10))
            plt.imshow(cv2.cvtColor(debug_image, cv2.COLOR_BGR2RGB))
            plt.title(f'Detected Elevations: {len(self.elevations)} points')
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(output_path, dpi=300)
            print(f"Matplotlib visualization saved to: {output_path}")
            plt.close()  # Close the figure to prevent display
        except Exception as e:
            print(f"Error saving matplotlib visualization: {e}")
        
        # Save separate images showing different detection stages
        try:
            # 1. Original boxes only
            boxes_only_image = self.original_image.copy()
            if hasattr(self, 'original_text_boxes'):
                for x, y, w, h in self.original_text_boxes:
                    cv2.rectangle(boxes_only_image, (x, y), (x+w, y+h), (0, 255, 0), 1)
            orig_boxes_path = output_path.replace('.jpg', '_original_boxes.jpg')
            cv2.imwrite(orig_boxes_path, boxes_only_image)
            print(f"Original boxes visualization saved to: {orig_boxes_path}")
            
            # 2. Merged boxes only
            merged_boxes_image = self.original_image.copy()
            for x, y, w, h in self.text_boxes:
                cv2.rectangle(merged_boxes_image, (x, y), (x+w, y+h), (0, 0, 255), 1)
            merged_boxes_path = output_path.replace('.jpg', '_merged_boxes.jpg')
            cv2.imwrite(merged_boxes_path, merged_boxes_image)
            print(f"Merged boxes visualization saved to: {merged_boxes_path}")
            
            # 3. Final elevations only
            elevations_only_image = self.original_image.copy()
            for i, elevation in enumerate(self.elevations):
                x, y, w, h = elevation['position']
                color = colors[i % len(colors)]
                cv2.rectangle(elevations_only_image, (x, y), (x+w, y+h), color, 2)
                label = f"{elevation['meters']}m"
                cv2.putText(elevations_only_image, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            elevations_path = output_path.replace('.jpg', '_elevations_only.jpg')
            cv2.imwrite(elevations_path, elevations_only_image)
            print(f"Elevations only visualization saved to: {elevations_path}")
        except Exception as e:
            print(f"Error saving additional visualizations: {e}")
        
        return debug_image
    
    def save_results(self, output_path='ocr_test/elevation_data.json'):
        """Save the results to a JSON file"""
        # Create output directory if it doesn't exist
        output_dir = os.path.dirname(output_path)
        os.makedirs(output_dir, exist_ok=True)
        
        results = {
            'elevations': [
                {
                    'meters': elevation['meters'],
                    'position': (
                        elevation['position'][0],
                        elevation['position'][1]
                    ),
                    'raw_text': elevation['raw_text']
                }
                for elevation in self.elevations
            ]
        }
        
        # Save the results to a JSON file
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        print(f"Results saved to {output_path}")
        return results
    
    def process_image(self, image_path, visualize=True):
        """Process an image to extract elevation data"""
        print(f"Processing image: {image_path}")
        
        # Load the image
        self.load_image(image_path)
        
        # Detect text boxes
        print("Detecting text boxes...")
        self.detect_text_boxes()
        print(f"Found {len(self.text_boxes)} text boxes")
        
        # Extract elevations
        print("Extracting elevation data...")
        self.extract_elevations()
        
        # Additional filtering to remove axis labels and other non-elevation markers
        filtered_elevations = []
        for elevation in self.elevations:
            x, y = elevation['center']
            
            # Skip items at the far left or right edges (likely axis labels)
            if x < 30 or x > self.width - 30:
                continue
                
            # Skip items at the very top or bottom (likely chart labels)
            if y < 30 or y > self.height - 30:
                continue
                
            # Keep only reasonably sized elevation values
            meters = int(elevation['meters'])
            if 2 <= meters <= 3000:  # Exclude unlikely elevations
                filtered_elevations.append(elevation)
        
        self.elevations = filtered_elevations
        print(f"Found {len(self.elevations)} elevation points after filtering")
        
        # Save results to JSON
        results = self.save_results()
        
        return results


# Example usage
if __name__ == "__main__":
    try:
        # Initialize the extractor with more inclusive settings
        extractor = SimpleElevationExtractor(
            min_box_size=5,
            max_box_size=400
        )
        
        # Fix the parameter signature mismatch issue
        # Make sure the process_image method has the show parameter
        if not hasattr(extractor.process_image, '__defaults__') or 'show' not in extractor.process_image.__code__.co_varnames:
            print("WARNING: process_image doesn't have 'show' parameter, using visualize=True only")
            show_param = False
        else:
            show_param = True
        
        # Process an image
        image_path = 'raw_data/img/profiles/adriatica-ionica-race_2022_stage-4.jpg'
        
        # Make sure the output directory exists
        output_dir = os.path.abspath('ocr_test')
        os.makedirs(output_dir, exist_ok=True)
        print(f"Created output directory: {output_dir}")
        
        # Process the image with visualization and optional show
        if show_param:
            results = extractor.process_image(image_path, visualize=True, show=True)
        else:
            results = extractor.process_image(image_path, visualize=True)
            # Manually show the visualization
            debug_image = extractor.original_image.copy()
            for x, y, w, h in extractor.text_boxes:
                cv2.rectangle(debug_image, (x, y), (x+w, y+h), (150, 150, 150), 1)
            
            for i, elevation in enumerate(extractor.elevations):
                x, y, w, h = elevation['position']
                cv2.rectangle(debug_image, (x, y), (x+w, y+h), (0, 0, 255), 2)
                label = f"{elevation['meters']}m"
                cv2.putText(debug_image, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            plt.figure(figsize=(16, 10))
            plt.imshow(cv2.cvtColor(debug_image, cv2.COLOR_BGR2RGB))
            plt.title(f'Detected Elevations: {len(extractor.elevations)} points')
            plt.axis('off')
            plt.show()
        
        # Print the results
        print("\n=== Extracted Elevations ===")
        for i, elevation in enumerate(results['elevations']):
            print(f"Elevation {i+1}: {elevation['meters']}m (at position {elevation['position']})")
            print(f"  Raw text: '{elevation['raw_text']}'")
        print(f"\nTotal elevations detected: {len(results['elevations'])}")
        
        # Explicitly list all created files
        print("\n=== Output Files ===")
        for filename in os.listdir(output_dir):
            file_path = os.path.join(output_dir, filename)
            if os.path.isfile(file_path):
                file_size = os.path.getsize(file_path)
                print(f"{filename}: {file_size} bytes")
                
        # Print summary of file operations
        print("\n=== Directory Information ===")
        print(f"Working directory: {os.getcwd()}")
        print(f"Output directory: {output_dir}")
        print(f"Directory exists: {os.path.exists(output_dir)}")
        print(f"Directory is writable: {os.access(output_dir, os.W_OK)}")
        
        # Try creating a test file directly
        test_file = os.path.join(output_dir, "test_write.txt")
        with open(test_file, 'w') as f:
            f.write("Test file to verify write permissions")
        
        if os.path.exists(test_file):
            print(f"Successfully created test file: {test_file}")
        else:
            print(f"Failed to create test file: {test_file}")
        
        # Try one more direct file writing approach with OpenCV
        cv_test_file = os.path.join(output_dir, "cv_test.jpg")
        test_image = extractor.original_image.copy()
        cv2.putText(test_image, "TEST IMAGE", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
        cv2.imwrite(cv_test_file, test_image)
        
        if os.path.exists(cv_test_file):
            size = os.path.getsize(cv_test_file)
            print(f"Successfully created OpenCV test image: {cv_test_file} ({size} bytes)")
        else:
            print(f"Failed to create OpenCV test image: {cv_test_file}")
            
    except Exception as e:
        import traceback
        print(f"Error: {e}")
        traceback.print_exc()