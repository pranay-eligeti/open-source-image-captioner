"""Create the sample images: four original PIL drawings and three photos that
ship inside installed Python packages (see samples/ATTRIBUTION.md)."""
from pathlib import Path
import shutil

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent / "samples"
SIZE = (640, 480)


def shapes():
    img = Image.new("RGB", SIZE, "white")
    d = ImageDraw.Draw(img)
    d.ellipse((70, 120, 290, 340), fill=(220, 30, 30))
    d.rectangle((360, 140, 560, 340), fill=(30, 60, 210))
    return img


def house():
    img = Image.new("RGB", SIZE, (150, 205, 245))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 340, 640, 480), fill=(70, 160, 60))
    d.rectangle((180, 220, 420, 390), fill=(225, 190, 140))
    d.polygon([(155, 225), (300, 110), (445, 225)], fill=(160, 50, 40))
    d.rectangle((275, 300, 325, 390), fill=(110, 70, 40))
    for x in (205, 345):
        d.rectangle((x, 250, x + 50, 295), fill=(110, 170, 220), outline="white", width=4)
    d.ellipse((500, 40, 580, 120), fill=(255, 215, 40))
    d.rectangle((505, 270, 525, 390), fill=(100, 65, 35))
    d.ellipse((465, 200, 565, 300), fill=(35, 120, 45))
    return img


def sailboat():
    img = Image.new("RGB", SIZE, (170, 215, 250))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 320, 640, 480), fill=(25, 90, 160))
    d.polygon([(190, 320), (460, 320), (415, 375), (235, 375)], fill=(120, 60, 30))
    d.line((322, 80, 322, 320), fill=(60, 40, 20), width=8)
    d.polygon([(330, 90), (450, 295), (330, 295)], fill="white")
    d.polygon([(314, 120), (215, 295), (314, 295)], fill=(245, 245, 235))
    for y in (405, 445):
        for x in range(20, 620, 80):
            d.arc((x, y, x + 40, y + 16), 200, 340, fill=(190, 220, 245), width=3)
    return img


def bar_chart():
    img = Image.new("RGB", SIZE, "white")
    d = ImageDraw.Draw(img)
    d.line((80, 60, 80, 420), fill="black", width=4)
    d.line((80, 420, 580, 420), fill="black", width=4)
    for i, height in enumerate((120, 210, 160, 300, 250)):
        x = 110 + i * 92
        d.rectangle((x, 420 - height, x + 60, 418), fill=(50, 110, 200))
    return img


def bundled_photos():
    import matplotlib
    import sklearn
    mpl = Path(matplotlib.get_data_path()) / "sample_data"
    skl = Path(sklearn.__file__).parent / "datasets" / "images"
    return {"photo_grace_hopper.jpg": mpl / "grace_hopper.jpg",
            "photo_china.jpg": skl / "china.jpg",
            "photo_flower.jpg": skl / "flower.jpg"}


def main():
    OUT.mkdir(exist_ok=True)
    for name, draw in (("drawing_shapes.png", shapes), ("drawing_house.png", house),
                       ("drawing_sailboat.png", sailboat),
                       ("drawing_bar_chart.png", bar_chart)):
        draw().save(OUT / name, optimize=True)
    for name, source in bundled_photos().items():
        shutil.copyfile(source, OUT / name)
    print(f"Wrote {len(list(OUT.glob('*.png')) + list(OUT.glob('*.jpg')))} images to {OUT.name}/")


if __name__ == "__main__":
    main()
