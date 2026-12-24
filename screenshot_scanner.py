from PIL import Image
import pytesseract

def extract_text(image):
    text = pytesseract.image_to_string(image)
    return text