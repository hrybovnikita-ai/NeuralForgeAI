from PIL import Image, ImageOps
from torchvision import transforms


def process_image(image_path):

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source)
        image = image.convert("L")

    # Convert light background to dark
    pixels = list(image.getdata())

    if sum(pixels) / len(pixels) > 127:
        image = ImageOps.invert(image)

    image = ImageOps.autocontrast(image)

    mask = image.point(lambda p: 255 if p > 40 else 0)
    bbox = mask.getbbox()

    if bbox is None:
        raise ValueError("No digit detected")

    image = image.crop(bbox)

    image.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    canvas = Image.new("L", (28, 28), 0)

    x = (28 - image.width) // 2
    y = (28 - image.height) // 2

    canvas.paste(image, (x, y))

    transform = transforms.ToTensor()

    return transform(canvas).unsqueeze(0)