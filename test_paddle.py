import os
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
import paddleocr
print("PaddleOCR OK:", paddleocr.__version__)
