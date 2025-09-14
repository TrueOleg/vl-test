from mlx_vlm import load, generate
from mlx_vlm.utils import load_config
from PIL import Image

# Загружаем модель
model, processor = load('mlx-community/deepseek-vl-7b-chat-8bit', lazy=True)
config = load_config('mlx-community/deepseek-vl-7b-chat-8bit')

# Загружаем ваше изображение
image = Image.open('street.jpg').convert('RGB')

# Создаем промпт
prompt = '<image>\nList all the scenes in this picture, just one word for each scene in string comma separated'

# Генерируем ответ
output = generate(model, processor, prompt, [image], verbose=True)
print(f'Ответ: {output}')