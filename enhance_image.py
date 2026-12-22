from PIL import Image, ImageFilter, ImageEnhance

# Open original image
img = Image.open("static/images/dashboard.jpg")

# Improve sharpness
img = img.filter(
    ImageFilter.UnsharpMask(
        radius=2,
        percent=200,
        threshold=3
    )
)

# Improve contrast slightly
img = ImageEnhance.Contrast(img).enhance(1.10)

# Save enhanced image
img.save("static/images/dashboard_sharp.jpg", quality=95)

print("Image enhanced successfully!")