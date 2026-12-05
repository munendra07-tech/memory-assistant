"""Record the live demo flow (docs/demo-video-script.md) as a captioned GIF: docs/media/demo.gif.

Drives an installed Google Chrome, headless, so no window has to stay visible. Not part of the app or its tests:
    pip install playwright pillow
    python scripts/record_demo_gif.py docs/media/demo.gif
Wake the demo first (open it once): on the free plan the first visit after a quiet spell takes about a minute.
"""
import io
import sys

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

URL = "https://memory-assistant-demo.onrender.com"
OUT = sys.argv[1]
W, H = 900, 820


def font(name, size):
    """Segoe UI on Windows; Pillow's built-in font elsewhere."""
    try:
        return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
    except OSError:
        return ImageFont.load_default(size=size)


FONT = font("segoeui.ttf", 22)
FONT_BIG = font("segoeuib.ttf", 34)
FONT_MID = font("segoeui.ttf", 26)
frames, durations = [], []


def add(img, caption, ms):
    img = img.convert("RGB")
    bar = 54
    canvas = Image.new("RGB", (img.width, img.height + bar), (20, 20, 28))
    canvas.paste(img, (0, 0))
    d = ImageDraw.Draw(canvas)
    tw = d.textlength(caption, font=FONT)
    d.text(((img.width - tw) / 2, img.height + 13), caption, font=FONT, fill=(255, 255, 255))
    frames.append(canvas)
    durations.append(ms)


def shot(page, caption, ms):
    add(Image.open(io.BytesIO(page.screenshot())), caption, ms)


def send(page, text, caption):
    box = page.locator("#message")
    box.click()
    for i in range(0, len(text), 4):  # a few frames of typing
        box.fill(text[: i + 4])
        shot(page, caption, 120)
    with page.expect_response(lambda r: "/memories/" in r.url and r.request.method == "GET", timeout=60000):
        page.click("button[type=submit]")  # the page refreshes its memory list after each reply
    page.wait_for_timeout(300)


def card(lines, ms):
    img = Image.new("RGB", (W, H), (24, 24, 32))
    d = ImageDraw.Draw(img)
    y = 230
    for text, font, color in lines:
        tw = d.textlength(text, font=font)
        d.text(((W - tw) / 2, y), text, font=font, fill=color)
        y += 62
    add(img, "github.com/munendra07-tech/memory-assistant", ms)


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_context(viewport={"width": W, "height": H}).new_page()
    page.on("dialog", lambda d: d.accept())
    page.goto(URL, wait_until="networkidle", timeout=120000)
    page.click("#forget")  # start from an empty list
    page.wait_for_timeout(800)
    page.reload(wait_until="networkidle")

    shot(page, "Memory Assistant: long-term memory for each user, stored in Qdrant", 2500)
    send(page, "I live in Pune", "Tell it a fact...")
    shot(page, "...it pulls out a short memory and stores it", 2800)
    send(page, "I work as a teacher", "Each fact is stored on its own")
    shot(page, "Each fact is stored on its own", 2200)

    page.reload(wait_until="networkidle")
    shot(page, "New chat (page reloaded): the memories are still there", 2200)
    send(page, "Where do I live?", "Ask about it in the new chat")
    shot(page, "It recalls the right memory, by meaning and keywords", 3000)
    send(page, "I live in Delhi", "Change a fact")
    page.locator("#h-all").scroll_into_view_if_needed()
    shot(page, "It replaces the old fact (Pune) instead of keeping both", 3200)

    with page.expect_response(lambda r: "/memories/" in r.url and r.request.method == "GET", timeout=60000):
        page.click("#forget")
    page.wait_for_timeout(300)
    shot(page, "Forget me: everything about this user is deleted", 2600)
    browser.close()

card([
    ("Hybrid search (embedding + BM25)", FONT_BIG, (255, 255, 255)),
    ("LongMemEval-S, 419 questions, turn-level all@5", FONT_MID, (190, 190, 200)),
    ("0.613  ->  0.716", FONT_BIG, (120, 220, 150)),
    ("Try it: memory-assistant-demo.onrender.com", FONT_MID, (190, 190, 200)),
], 4500)

small = [f.resize((720, int(f.height * 720 / f.width)), Image.LANCZOS) for f in frames]
pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in small]
pal[0].save(OUT, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True)
print(len(frames), "frames,", sum(durations) / 1000, "s")
