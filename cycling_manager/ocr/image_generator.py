import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def generate_meters():
    
    '''Function to generate random meter strings'''

    random_integers = str(random.randint(1, 2500))

    string_m = 'm'

    combined_string = random_integers + string_m

    return combined_string

def generate_km():
    
    """Function to generate random km strings"""

    random_integers = str(round(random.uniform(1, 21),1))

    string_m = 'km'

    combined_string = random_integers + ' ' + string_m

    return combined_string

def generate_inclination():
    
    """Function to generate random %strings"""

    random_integers = str(round(random.uniform(1, 15),1))

    string_m = '%'

    combined_string = random_integers + string_m

    return combined_string


def generate_random_box(occupied_boxes, width, height, text_width, text_height):
    
    '''Function the gerenater random boxes on image'''
    
    max_attempts = 100
    for _ in range(max_attempts):
        x = random.randint(0, width - text_width)
        y = random.randint(0, height - text_height)
        new_box = np.array([
            [x, y],
            [x + text_width, y],
            [x + text_width, y + text_height],
            [x, y + text_height]
        ])
        overlap = any(
            intersect(new_box, existing_box) for existing_box in occupied_boxes
        )
        if not overlap:
            return new_box
    return None

def intersect(box1, box2):
    for point in box1:
        if (
            box2[0][0] <= point[0] <= box2[1][0] and
            box2[0][1] <= point[1] <= box2[2][1]
        ):
            return True
    return False

def create_image_with_multiple_texts(texts, font_size=12):
    
    ''''''
    
    width, height = 800, 600
    background_color = (255, 255, 255)
    image = Image.new("RGB", (width, height), background_color)
    
    font = ImageFont.truetype('../../raw_data/fonts/cmunss.ttf', font_size)  # Load the default font
    draw = ImageDraw.Draw(image)
    
    occupied_boxes = []
    text_boxes = []  # Store bounding boxes and texts
    
    for text in texts:
        text_width, text_height = draw.textsize(text, font=font)
        
        box = generate_random_box(occupied_boxes, width, height, text_width, text_height)
        
        if box is not None:
            occupied_boxes.append(box)
            text_boxes.append((box, text))
            
            text_color = (0, 0, 0)
            draw.text((box[0][0], box[0][1]), text, font=font, fill=text_color)
    
    return image, text_boxes


if __name__ == '__main__':
    # Example usage
    texts = [random.choice([generate_meters(), generate_km(), generate_inclination()]) for i in range(15)]
    image, text_boxes = create_image_with_multiple_texts(texts)

    # Save the image

    path_to_save = '../raw_data/ocr/recognizer'

    image.save("random_text_image.png")
    print("Image saved as random_text_image.png")

    # Print text boxes
    for box, text in text_boxes:
        print(f"Bounding Box: {box} | Text: '{text}'")
