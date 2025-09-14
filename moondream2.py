from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image

model = AutoModelForCausalLM.from_pretrained(
    "vikhyatk/moondream2",
    revision="2025-06-21",
    trust_remote_code=True,
    device_map={"": "mps"}  # ...or 'mps', on Apple Silicon
)

# Load an image - you can change this to any image file you have
image = Image.open("street.jpg")  # Using car.jpg from your workspace

# # Captioning
# print("Short caption:")
# print(model.caption(image, length="short")["caption"])

# print("\nNormal caption:")
# for t in model.caption(image, length="normal", stream=True)["caption"]:
#     # Streaming generation example, supported for caption() and detect()
#     print(t, end="", flush=True)
# print(model.caption(image, length="normal"))

# Visual Querying
print("\nVisual query: 'List all the scenes in this picture, just one word for each scene in string comma separated'")
print(model.query(image, "List all the scenes in this picture, just one word for each scene in string comma separated")["answer"])

# # Object Detection
# print("\nObject detection: 'face'")
# objects = model.detect(image, "face")["objects"]
# print(f"Found {len(objects)} face(s)")

# # Pointing
# print("\nPointing: 'person'")
# points = model.point(image, "person")["points"]
# print(f"Found {len(points)} person(s)")
