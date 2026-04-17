
from pathlib import Path
import json
import random
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2

ROOT = Path(".")
OUT = ROOT / "data" / "english_v3_stageA"
IMG_DIR = OUT / "images"
CTRL_OUTLINE_DIR = OUT / "control_outline"
CTRL_BLANK_DIR = OUT / "control_blank"

for d in [IMG_DIR, CTRL_OUTLINE_DIR, CTRL_BLANK_DIR]:
    d.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 512
FONT_PX = 340
SEED = 42
random.seed(SEED)

TRAIN_LETTERS = list("abcdefghijklmnopqrstuvw")
VAL_LETTERS = list("xyz")

TARGET_FONTS = {
    "Arial": "assets/fonts/arial.ttf",
    "Courier New": "assets/fonts/cour.ttf",
}

SOURCE_FONT_NAME = "Arial"
SOURCE_FONT_PATH = TARGET_FONTS[SOURCE_FONT_NAME]

# 为了保证足够 optimizer steps：
# 46 个基础训练样本（23 letters * 2 fonts）
# blank-only: 每条重复 10 次 => 460 rows
# mixed 70/30: 每条重复 10 次，其中 7 blank + 3 outline => 460 rows
REPEAT_FACTOR = 10
MIXED_BLANK_COPIES = 7
MIXED_OUTLINE_COPIES = 3

FONT_STYLE_PROMPTS = {
    "Arial": (
        "Arial style, clean sans-serif printed font, smooth terminals, "
        "no decorative tail, no serif, black glyph on white background"
    ),
    "Courier New": (
        "Courier New style, monospace typewriter font, small terminal tails, "
        "typewriter-like endings, black glyph on white background"
    ),
}

LETTER_SPECIFIC_HINTS = {
    "a": {
        "Arial": "double-storey a without a small lower-right tail",
        "Courier New": "double-storey a with a small lower-right tail",
    },
    "z": {
        "Arial": "clean sans-serif z without extra terminal tail",
        "Courier New": "monospace z with small terminal tails",
    },
}

def slugify(x: str) -> str:
    return x.lower().replace(" ", "_").replace("-", "_")

def render_letter(letter: str, font_path: str, size: int = 512, font_px: int = 340) -> Image.Image:
    img = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, font_px)

    bbox = draw.textbbox((0, 0), letter, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = (size - w) // 2 - bbox[0]
    y = (size - h) // 2 - bbox[1]
    draw.text((x, y), letter, fill=(0, 0, 0), font=font)
    return img

def make_outline(letter: str, font_path: str, size: int = 512) -> Image.Image:
    img = render_letter(letter, font_path, size=size, font_px=FONT_PX)
    gray = np.array(img.convert("L"))

    # 黑字白底 -> 提取轮廓
    _, bw_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    edges = cv2.Canny(bw_inv, 100, 200)

    # 轻微膨胀，让线条更清楚但仍保持 thin outline
    kernel = np.ones((2, 2), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    outline = 255 - edges
    rgb = np.stack([outline, outline, outline], axis=-1)
    return Image.fromarray(rgb.astype(np.uint8))

def make_blank(size: int = 512) -> Image.Image:
    arr = np.full((size, size, 3), 255, dtype=np.uint8)
    return Image.fromarray(arr)

def build_prompt(letter: str, font_name: str) -> str:
    base = f"letter {letter}, {FONT_STYLE_PROMPTS[font_name]}"
    extra = LETTER_SPECIFIC_HINTS.get(letter, {}).get(font_name, "")
    if extra:
        return f"{base}, {extra}"
    return base

def dump_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def build_split(split_name: str, letters: list[str]):
    blank_rows = []
    mixed_rows = []
    val_simple_rows = []

    blank_path = CTRL_BLANK_DIR / f"{split_name}_blank.png"
    if not blank_path.exists():
        make_blank(IMAGE_SIZE).save(blank_path)

    for font_name, font_path in TARGET_FONTS.items():
        font_slug = slugify(font_name)

        for letter in letters:
            name = f"{split_name}_{font_slug}_{letter}.png"
            image_path = IMG_DIR / name
            outline_path = CTRL_OUTLINE_DIR / name

            target_img = render_letter(letter, font_path, size=IMAGE_SIZE, font_px=FONT_PX)
            outline_img = make_outline(letter, SOURCE_FONT_PATH, size=IMAGE_SIZE)

            target_img.save(image_path)
            outline_img.save(outline_path)

            prompt = build_prompt(letter, font_name)

            base_row = {
                "image": str(image_path.as_posix()),
                "text": prompt,
                "char": letter,
                "font_name": font_name,
                "control_source_font": SOURCE_FONT_NAME,
            }

            # validation / inspection 用简单版
            row_val_blank = dict(base_row)
            row_val_blank["conditioning_image"] = str(blank_path.as_posix())
            row_val_blank["control_type"] = "blank"
            val_simple_rows.append(row_val_blank)

            row_val_outline = dict(base_row)
            row_val_outline["conditioning_image"] = str(outline_path.as_posix())
            row_val_outline["control_type"] = "outline"
            val_simple_rows.append(row_val_outline)

            # blank-only 训练：每条重复 10 次
            if split_name == "train":
                for rep in range(REPEAT_FACTOR):
                    row_blank = dict(base_row)
                    row_blank["conditioning_image"] = str(blank_path.as_posix())
                    row_blank["control_type"] = "blank"
                    row_blank["repeat_id"] = rep
                    blank_rows.append(row_blank)
            else:
                row_blank = dict(base_row)
                row_blank["conditioning_image"] = str(blank_path.as_posix())
                row_blank["control_type"] = "blank"
                row_blank["repeat_id"] = 0
                blank_rows.append(row_blank)

            # mixed 70/30：每条 7 blank + 3 outline
            if split_name == "train":
                for rep in range(MIXED_BLANK_COPIES):
                    row_mixed_blank = dict(base_row)
                    row_mixed_blank["conditioning_image"] = str(blank_path.as_posix())
                    row_mixed_blank["control_type"] = "blank"
                    row_mixed_blank["repeat_id"] = rep
                    mixed_rows.append(row_mixed_blank)

                for rep in range(MIXED_OUTLINE_COPIES):
                    row_mixed_outline = dict(base_row)
                    row_mixed_outline["conditioning_image"] = str(outline_path.as_posix())
                    row_mixed_outline["control_type"] = "outline"
                    row_mixed_outline["repeat_id"] = MIXED_BLANK_COPIES + rep
                    mixed_rows.append(row_mixed_outline)
            else:
                row_mixed_blank = dict(base_row)
                row_mixed_blank["conditioning_image"] = str(blank_path.as_posix())
                row_mixed_blank["control_type"] = "blank"
                row_mixed_blank["repeat_id"] = 0
                mixed_rows.append(row_mixed_blank)

                row_mixed_outline = dict(base_row)
                row_mixed_outline["conditioning_image"] = str(outline_path.as_posix())
                row_mixed_outline["control_type"] = "outline"
                row_mixed_outline["repeat_id"] = 1
                mixed_rows.append(row_mixed_outline)

    random.shuffle(blank_rows)
    random.shuffle(mixed_rows)
    return blank_rows, mixed_rows, val_simple_rows

train_blank_rows, train_mixed_rows, train_preview_rows = build_split("train", TRAIN_LETTERS)
val_blank_rows, val_mixed_rows, val_preview_rows = build_split("val", VAL_LETTERS)

dump_jsonl(OUT / "metadata_train_v3_blankonly.jsonl", train_blank_rows)
dump_jsonl(OUT / "metadata_train_v3_mixed7030.jsonl", train_mixed_rows)

dump_jsonl(OUT / "metadata_val_v3_blankonly.jsonl", val_blank_rows)
dump_jsonl(OUT / "metadata_val_v3_mixed7030.jsonl", val_mixed_rows)

dump_jsonl(OUT / "metadata_preview_train_v3.jsonl", train_preview_rows)
dump_jsonl(OUT / "metadata_preview_val_v3.jsonl", val_preview_rows)

print("saved to:", OUT.resolve())
print("train blank-only:", len(train_blank_rows))
print("train mixed7030:", len(train_mixed_rows))
print("val blank-only:", len(val_blank_rows))
print("val mixed7030:", len(val_mixed_rows))
print("preview train:", len(train_preview_rows))
print("preview val:", len(val_preview_rows))
