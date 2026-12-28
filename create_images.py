"""
Creates synthetic training images for YOLO (oriented bounding boxes, OBB).

Every image shows some cards on a random background, seen from a random angle and in bad photo quality.
Only the ARTWORK of a card is labeled, so the detection works with every language of the game.

The Deluxe Edition has other artworks. Its files end with a D (CH28D.png), and its cards are separate classes.
The backs of the cards also lie on the table, but without a label, so the model learns to ignore the draw pile.

Install:   pip install albumentations==2.0.8            (also installs numpy and opencv)
Usage:     python create_images.py 80000            creates dataset/ (incl. cards.yaml for the training)
           python create_images.py 30 --preview     creates preview/ with the labels drawn into the images
"""
import argparse
import colorsys
import math
import os
import random
from collections import Counter
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from typing import NamedTuple

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"  # no online version check on every start
import albumentations as A
import cv2
import numpy as np

cv2.setNumThreads(1)  # the work is already split into one process per CPU core

# ---------------------------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------------------------
CARDS = sorted(Path("sources/cards").glob("*.png"))  # the position in this list is the class id
CLASS_IDS = {path: class_id for class_id, path in enumerate(CARDS)}
BACKS = sorted(Path("sources/backs").glob("*.png"))  # optional, get no label
BACKGROUNDS = sorted(Path("sources/backgrounds").glob("*.jpg"))

IMAGE_SIZES = [(1280, 960), (960, 1280), (1280, 720), (720, 1280), (1024, 1024)]  # width, height
CARDS_PER_IMAGE = (1, 12)  # min, max
BACKS_PER_IMAGE = (1, 3)  # min, max, only for the images with backs
MAX_TILT = 55  # how far the camera is tilted, in degrees
MIN_VISIBLE = 0.6  # at least this share of every artwork must not be covered by other cards
MIN_SIMILARITY = 0.5  # how similar every artwork must be before and after the photo effects (0 = destroyed, 1 = same)

VAL_SHARE = 0.1  # share of the images used for validation
EMPTY_SHARE = 0.03  # share of images without cards, against false detections
BACK_SHARE = 0.3  # share of images with backs of cards, for example the draw pile (also in images without cards)
SLEEVE_SHARE = 0.65  # share of images with cards in sleeves ...
GLOSSY_SHARE = 0.55  # ... and how many of these sleeves are glossy (the others are matte)
MEGA_GLARE_SHARE = 0.15  # share of the cards in glossy sleeves where about half of the artwork is only white
FINGER_SHARE = 0.15  # share of images with a finger in it
SHADOW_SHARE = 0.35  # share of images with the shadow of the player ...
SHADOW_ON_ARTWORK_SHARE = 0.6  # ... and how many of these shadows end in the middle of an artwork
SIDE_LAMP_SHARE = 0.15  # share of images with a lamp on one side of the table, so the other side is darker
COLORED_LIGHT_SHARE = 0.2  # share of images with colored light, for example from LED stripes or a very warm lamp
DARK_SHARE = 0.25  # share of images in a dark room ...
DARK_SHADOW_SHARE = 0.5  # ... how many of them also have a shadow (instead of SHADOW_SHARE) ...
BRIGHTENED_SHARE = 0.4  # ... and how many are brightened by the phone, which makes the noise visible


class Layout(NamedTuple):
    """Geometry of a card scan in pixels."""
    width: int
    height: int
    art_box: np.ndarray  # label: corners of the artwork clockwise, from top left
    art_outline: np.ndarray  # exact outline, used to cut out the artwork
    deluxe: bool = False


# There are two types of cards in both editions. The type is recognized by the size of the scan and the file name
LAYOUTS = {(layout.width, layout.height, layout.deluxe): layout for layout in [
    # Normal cards (portrait)
    Layout(731, 1022, np.float32([(90, 170), (640, 170), (640, 568), (90, 568)]),
           np.int32([(88, 167), (627, 167), (627, 235), (643, 265), (643, 556), (620, 566), (590, 584), (142, 584),
                     (112, 566), (88, 556)])),
    # Cursed items (landscape)
    Layout(1022, 731, np.float32([(60, 130), (480, 130), (480, 545), (60, 545)]),
           np.int32([(48, 126), (488, 126), (488, 550), (48, 550)])),
    # Deluxe Edition: the artworks also cover the frame. The strip on the left with the number and the suit is left out,
    # because its text depends on the language
    Layout(731, 1022, np.float32([(142, 57), (680, 57), (680, 570), (142, 570)]),
           np.int32([(178, 0), (731, 0), (731, 592), (680, 592), (658, 576), (520, 564), (365, 560), (210, 564),
                     (73, 576), (55, 592), (0, 592), (0, 490), (140, 490), (140, 160), (178, 115)]), True),
    Layout(1022, 731, np.float32([(142, 51), (494, 51), (494, 676), (142, 676)]),
           np.int32([(172, 0), (494, 0), (494, 731), (0, 731), (0, 630), (136, 630), (136, 155), (172, 115)]), True),
]}
PAD = 36  # space around the card for the border of the sleeve

# ---------------------------------------------------------------------------------------------------------------------
# Photo effects
#
# Each block is one step on the way from the table to the finished photo. OneOf picks ONE effect of a block and p is
# the probability that the block is used at all. So the effects are mixed, but never all of them at the same time.
# Only effects that do not move any pixels are allowed here, otherwise the labels would be wrong.
# ---------------------------------------------------------------------------------------------------------------------
def led_stripes(image, **_):
    """Dark stripes of flickering LED lamps. The camera reads the photo line by line, while the lamp gets darker."""
    h, w = image.shape[:2]
    vertical = random.random() < 0.5  # depends on how the phone is held
    length = w if vertical else h
    wave = np.sin(np.arange(length) / length * 2 * math.pi * random.uniform(3, 20) + random.uniform(0, 2 * math.pi))
    darkness = (wave + 1) / 2 * random.uniform(0.15, 0.55)  # 0 = unchanged, 1 = black
    tint = [random.uniform(0.8, 1) for _ in range(3)]  # the stripes are often slightly colored
    light = 1 - darkness[:, None] * tint
    light = light[None, :] if vertical else light[:, None]
    return (image * light).astype(np.uint8)


EFFECTS = A.Compose([
    # Light: shadows, reflections, uneven brightness, flickering lamps
    A.OneOf([
        A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_limit=(1, 2), shadow_intensity_range=(0.3, 0.6)),
        A.PlasmaShadow(shadow_intensity_range=(0.3, 0.7)),
        A.RandomSunFlare(flare_roi=(0, 0, 1, 1), src_radius=200),
        A.Illumination(mode="gaussian", intensity_range=(0.1, 0.2)),
        A.Illumination(mode="linear", intensity_range=(0.1, 0.2)),
        A.Lambda(image=led_stripes, p=0.5),
    ], p=0.5),
    # Exposure: too bright, low or high contrast (too dark: see take_photo)
    A.OneOf([
        A.RandomBrightnessContrast(brightness_limit=(0.1, 0.35), contrast_limit=(-0.2, 0.4)),
        A.RandomGamma(gamma_limit=(50, 200)),
        A.RandomToneCurve(scale=0.3),
        A.CLAHE(),
    ], p=0.5),
    # Color: warm or cold lamps, wrong white balance, black and white
    A.OneOf([
        A.PlanckianJitter(),
        A.ColorJitter(brightness=0, contrast=0, saturation=(0.3, 1.7), hue=(-0.06, 0.06)),
        A.RGBShift(30, 30, 30),
        A.ToGray(),
    ], p=0.5),
    # In front of the camera: fog (greasy lens), rain, dirt, covered spots
    A.OneOf([
        A.RandomFog(fog_coef_range=(0.2, 0.6)),
        A.RandomRain(blur_value=3),
        A.Spatter(mode="rain"),
        A.CoarseDropout(num_holes_range=(5, 30), hole_height_range=(0.01, 0.05), hole_width_range=(0.01, 0.05),
                        fill="random_uniform"),
    ], p=0.25),
    # Lens: shaky hand, wrong focus, color fringes
    A.OneOf([
        A.MotionBlur(blur_limit=(5, 17)),
        A.Defocus(radius=(2, 5)),
        A.GaussianBlur(sigma_limit=(0.8, 2.5)),
        A.ZoomBlur(max_factor=(1.01, 1.04)),
        A.ChromaticAberration(),
    ], p=0.45),
    # Sensor: noise in dark rooms
    A.OneOf([
        A.ISONoise(intensity=(0.2, 0.7)),
        A.ShotNoise(scale_range=(0.02, 0.15)),
        A.GaussNoise(std_range=(0.03, 0.12)),
        A.SaltAndPepper(amount=(0.005, 0.03)),
    ], p=0.4),
    # Software: low resolution, strong compression, sharpening of the phone
    A.OneOf([
        A.Downscale(scale_range=(0.35, 0.75), interpolation_pair={"downscale": cv2.INTER_AREA,
                                                                  "upscale": cv2.INTER_LINEAR}),
        A.ImageCompression(quality_range=(12, 50)),
        A.Sharpen(alpha=(0.3, 0.8)),
        A.Emboss(alpha=(0.2, 0.5)),
        A.Posterize(num_bits=(3, 5)),
    ], p=0.5),
])


# ---------------------------------------------------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)  # every file is only read once per process
def load_image(path, max_size=2000):
    image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    scale = min(1, max_size / max(image.shape))
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=None)
def get_layout(path):
    height, width = load_image(path).shape[:2]
    return LAYOUTS.get((width, height, is_deluxe(path)))


def is_deluxe(path):
    return path.stem.endswith("D")


def create_card(path):
    """Puts the artwork into the frame of a random other card. Title, text, number and color are no hint anymore."""
    if path in BACKS:
        return load_image(path)
    layout = get_layout(path)
    frame = random.choice([other for other in CARDS if get_layout(other) is layout])  # same type
    mask = cv2.fillPoly(np.zeros((layout.height, layout.width), np.uint8), [layout.art_outline], 255)
    card = load_image(frame).copy()
    cv2.copyTo(load_image(path), mask, card)
    return card


def create_reflection(layout, glossy, light_angle):
    """Light on a sleeve as mask (0-255). Glossy: hard bands and streaks. Matte: one wide and soft glow."""
    h, w = layout.height + 2 * PAD, layout.width + 2 * PAD
    mask = np.zeros((h, w), np.uint8)
    for _ in range(random.randint(0, 4) if glossy else 1):
        # A reflection is a rotated rectangle: thin streak, window or band across the whole card
        if glossy:
            size = random.uniform(0.1, 1.5) * h, random.choice([0.01, 0.03, 0.15, 0.3]) * w
            strength, blur = random.randint(60, 240), random.choice([3, 9, 31])
        else:
            size, strength, blur = (0.9 * w, 0.4 * w), random.randint(40, 150), 301
        center = random.uniform(0, w), random.uniform(0, h)
        light = cv2.fillPoly(np.zeros_like(mask), [np.int32(cv2.boxPoints((center, size, light_angle)))], strength)
        mask = cv2.max(mask, cv2.blur(light, (blur, blur)))
    return mask


def create_mega_glare(layout, light_angle):
    """Extreme reflection as mask (0-255): a white band that hides 35 to 60 % of the artwork, the rest stays visible."""
    # Distance of every pixel across the direction of the light
    y, x = np.indices((layout.height + 2 * PAD, layout.width + 2 * PAD), np.float32)
    distance = y * math.cos(math.radians(light_angle)) - x * math.sin(math.radians(light_angle))
    # The band starts and ends at percentages of the artwork, so the hidden part always has the right size
    left, top, right, bottom = np.int32([*layout.art_box[0], *layout.art_box[2]]) + PAD
    hidden = random.uniform(0.35, 0.6)
    start = random.uniform(0, 1 - hidden)
    low, high = np.quantile(distance[top:bottom, left:right], [start, start + hidden])
    glare = np.uint8((distance > low) & (distance < high)) * random.randint(235, 255)
    blur = random.choice([5, 25, 61])  # hard or soft border
    return cv2.blur(glare, (blur, blur))


def add_sleeve(card, layout, sleeve, light_angle):
    """Returns the card with an alpha channel and a transparent border. sleeve: None, "glossy" or "matte"."""
    if sleeve == "matte":  # milky foil: a bit blurry and less contrast
        haze = random.uniform(0.05, 0.3)
        card = cv2.GaussianBlur(card, (0, 0), random.uniform(0.5, 2))
        card = cv2.convertScaleAbs(card, alpha=1 - haze, beta=200 * haze)

    border = (PAD,) * 4
    color = cv2.copyMakeBorder(card, *border, cv2.BORDER_CONSTANT, value=(210, 210, 210))
    alpha = cv2.copyMakeBorder(np.full(card.shape[:2], 255, np.uint8), *border, cv2.BORDER_CONSTANT, value=0)
    if sleeve:
        light = create_reflection(layout, sleeve == "glossy", light_angle)
        if sleeve == "glossy" and random.random() < MEGA_GLARE_SHARE:
            light = cv2.max(light, create_mega_glare(layout, light_angle))
        color = cv2.add(color, cv2.multiply(255 - color, cv2.merge([light] * 3), scale=1 / 255))  # only gets brighter
        gap = random.randint(1, PAD - 8)  # sleeves have different sizes
        inside = np.s_[gap:-gap, gap:-gap]
        alpha[inside] = cv2.max(alpha, cv2.max(light, random.randint(30, 100)))[inside]
    return np.dstack([color, alpha])


# ---------------------------------------------------------------------------------------------------------------------
# Layout: where are the cards and from where does the camera look at them?
#
# All positions are calculated with 3x3 matrices (homographies): card -> table -> photo. The same matrix is used for
# the pixels and for the label, so the label always fits exactly.
# ---------------------------------------------------------------------------------------------------------------------
def transform(points, matrix):
    return cv2.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), matrix).reshape(-1, 2)


def scale_and_move(scale, x, y):
    return np.array([[scale, 0, x], [0, scale, y], [0, 0, 1]], float)


def card_corners(layout):
    """Corners of a card including the space for the sleeve."""
    right, bottom = layout.width + PAD, layout.height + PAD
    return np.float32([(-PAD, -PAD), (right, -PAD), (right, bottom), (-PAD, bottom)])


def place_cards(layouts, width, height):
    """Returns the matrix of the table and one matrix for each card."""
    count = len(layouts)
    # Table: put the cards into random cells of a grid. Cells smaller than the cards let them overlap a bit
    columns = round(math.sqrt(count * width / height) * random.uniform(0.7, 1.4))  # fits to portrait and landscape
    columns = min(max(columns, 1), max(count, 1))
    rows = math.ceil(count / columns)
    cells = random.sample([(x, y) for x in range(columns) for y in range(rows)], count)
    cell = random.uniform(0.75, 1.15) * math.hypot(731, 1022)  # diagonal of a card
    all_angle, max_angle = random.uniform(0, 360), random.choice([5, 20, 180])  # neatly laid out ... chaotic
    cards = []
    for layout, (x, y) in zip(layouts, cells):
        angle = math.radians(all_angle + random.uniform(-max_angle, max_angle))
        rotate = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
        x, y = [(value + random.uniform(-0.1, 0.1)) * cell for value in (x, y)]
        cards.append(scale_and_move(1, x, y) @ rotate @ scale_and_move(1, -layout.width / 2, -layout.height / 2))

    # Camera: move the center of the table to 0/0, tilt it in 3D and look at it from some distance
    corners = [transform(card_corners(layout), card) for layout, card in zip(layouts, cards)]
    corners = np.concatenate(corners or [np.float32([(0, 0), (1000, 1000)])])  # images without cards: any area
    center, size = (corners.min(0) + corners.max(0)) / 2, np.ptp(corners, axis=0).max()
    tilt, direction = math.radians(random.uniform(0, MAX_TILT)), random.uniform(0, 2 * math.pi)
    rotation = cv2.Rodrigues(np.array([math.cos(direction), math.sin(direction), 0]) * tilt)[0]
    camera = np.column_stack([rotation[:, 0], rotation[:, 1], [0, 0, random.uniform(1.3, 3)]])
    table = camera @ scale_and_move(1 / size, *(-center / size))

    # Photo: scale and move everything, so that ALL card corners are inside of the image. Because of this, there can
    # never be coordinates outside of the image, no matter what the camera angle is
    corners = transform(corners, table)
    low, extent = corners.min(0), np.ptp(corners, axis=0)
    scale = min(width / extent[0], height / extent[1]) * random.uniform(0.6, 0.98)
    free = np.array([width, height]) - extent * scale
    table = scale_and_move(scale, *(free * [random.random(), random.random()] - low * scale)) @ table
    return table, [table @ card for card in cards]


def all_visible(paths, matrices, width, height):
    """Checks that no artwork is covered too much by the cards on top of it. The backs may be covered."""
    canvas = np.zeros((height, width), np.uint8)
    areas = {}
    for number, (path, matrix) in enumerate(zip(paths, matrices), start=1):
        layout = get_layout(path)
        cv2.fillPoly(canvas, [np.int32(transform(card_corners(layout), matrix))], 0)
        if path in CLASS_IDS:
            art = np.int32(transform(layout.art_box, matrix))
            cv2.fillPoly(canvas, [art], number)
            areas[number] = max(1, cv2.contourArea(art))
    return all((canvas == number).sum() >= MIN_VISIBLE * area for number, area in areas.items())


# ---------------------------------------------------------------------------------------------------------------------
# Image
# ---------------------------------------------------------------------------------------------------------------------
# Amount of light (0-1) for every pixel value (0-255) and back (0-65535 = 0-1), standard formulas of sRGB
values = np.linspace(0, 1, 256)
LIGHT_OF_PIXEL = np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4).astype(np.float32)
values = np.linspace(0, 1, 65536)
PIXEL_OF_LIGHT = np.where(values <= 0.0031308, values * 12.92, 1.055 * values ** (1 / 2.4) - 0.055)
PIXEL_OF_LIGHT = np.round(PIXEL_OF_LIGHT * 255).astype(np.uint8)


def draw_card(photo, card, layout, matrix):
    """Draws a card with alpha channel into the photo."""
    x, y, w, h = cv2.boundingRect(transform(card_corners(layout), matrix))  # only calculate the part with the card
    x, y = max(0, x), max(0, y)
    part = photo[y:y + h, x:x + w]
    # Shrink the card first, otherwise fine lines would flicker
    shrink = min(1, 1.5 * max(w, h) / max(card.shape))
    card = cv2.resize(card, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    matrix = scale_and_move(1, -x, -y) @ matrix @ scale_and_move(1, -PAD, -PAD) @ scale_and_move(1 / shrink, 0, 0)
    card = cv2.warpPerspective(card, matrix, (part.shape[1], part.shape[0]), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT)
    alpha = card[..., 3:] / np.float32(255)
    part[:] = card[..., :3] * alpha + part * (1 - alpha)


def draw_finger(photo, light):
    """A finger that reaches into the photo from the border."""
    h, w = photo.shape[:2]
    start = random.choice([(0, random.randrange(h)), (w, random.randrange(h)), (random.randrange(w), h)])
    end = [round(a + (b / 2 - a) * random.uniform(0.2, 0.6)) for a, b in zip(start, (w, h))]
    skin = LIGHT_OF_PIXEL[np.array(random.choice([(235, 190, 160), (180, 125, 95), (95, 65, 50)]))]
    skin = PIXEL_OF_LIGHT[(skin * light * 65535).astype(int)].tolist()
    cv2.line(photo, start, end, skin, round(w * random.uniform(0.03, 0.07)), cv2.LINE_AA)


def shadow_of_hand(size, point):
    """Arm with a hand and a phone. The border of the hand is close to the point."""
    radius = size * random.uniform(0.08, 0.3)
    angle = random.uniform(0, 2 * math.pi)
    direction = np.array([math.cos(angle), math.sin(angle)])
    hand = point + direction * radius
    turned = angle + random.uniform(-1, 1)
    arm = hand + np.array([math.cos(turned), math.sin(turned)]) * 3 * size  # ends outside of the photo
    shapes = [cv2.ellipse2Poly(hand.astype(int).tolist(), [round(radius), round(radius * random.uniform(0.6, 1))],
                               round(math.degrees(angle)), 0, 360, 5)]
    for _ in range(random.randint(0, 3)):  # fingers and phone
        center = hand + [random.gauss(0, 0.08 * size), random.gauss(0, 0.08 * size)]
        axes = [round(size * random.uniform(0.05, 0.25)) for _ in range(2)]
        shapes.append(cv2.ellipse2Poly(center.astype(int).tolist(), axes, random.randrange(180), 0, 360, 5))
    side = np.array([-math.sin(turned), math.cos(turned)]) * radius * random.uniform(0.4, 0.9)
    shapes.append(np.array([hand - side, hand + side, arm + side, arm - side]))
    return shapes


def shadow_with_edge(size, point, steps):
    """Everything on one side of an edge is dark. The edge is straight or has steps and goes through the point."""
    edge = [(-3 * size, 0.0)]
    x = -size * random.uniform(0.5, 1)
    while steps and x < size:
        height = edge[-1][1]
        edge.append((x, height))
        x += size * random.choice([0, 0, random.uniform(0, 0.1)])  # vertical or slanted step
        edge.append((x, height + size * random.uniform(0.03, 0.2) * random.choice([-1, 1])))
        x += size * random.uniform(0.05, 0.35)
    edge.append((3 * size, edge[-1][1]))
    edge = np.array(edge)
    edge[:, 1] -= np.interp(0, edge[:, 0], edge[:, 1])  # move the edge to the point
    area = np.vstack([edge, [(3 * size, 5 * size), (-3 * size, 5 * size)]])
    angle = random.uniform(0, 2 * math.pi)
    rotation = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
    return [area @ rotation + point]


def shadow_from_above(size, point, phone):
    """The player bends over the cards. Shadow of the phone in both hands, or of the head and the shoulders."""
    def ellipse(x, y, width, height):
        return cv2.ellipse2Poly((round(x), round(y)), (round(width), round(height)), 0, 0, 360, 5)

    if phone:
        w = size * random.uniform(0.1, 0.25)  # half of the size of the phone
        h = w * random.uniform(0.45, 0.6)
        shapes = [np.array([(-w, -h), (w, -h), (w, h), (-w, h)])]
        for side in (-1, 1):
            shapes.append(ellipse(side * w, h * random.uniform(-0.3, 0.6), 0.35 * w, 0.5 * w))  # hand
            arm = np.array([(0.8 * w, 0), (1.3 * w, 0), (2 * w, 3 * size), (1.2 * w, 3 * size)])
            shapes.append(arm * (side, 1))
    else:
        r = size * random.uniform(0.07, 0.18)
        shapes = [ellipse(0, 0, r, 1.2 * r), ellipse(0, 3.2 * r, 2.6 * r, 2.2 * r),
                  np.array([(-2.6 * r, 3.2 * r), (2.6 * r, 3.2 * r), (2.6 * r, 3 * size), (-2.6 * r, 3 * size)])]

    # Move a random point of the border to the given point, and turn everything around it
    i = random.randrange(len(shapes[0]))
    border = shapes[0][i] + (shapes[0][i - 1] - shapes[0][i]) * random.random()
    angle = random.uniform(0, 2 * math.pi)
    rotation = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
    return [(shape - border) @ rotation + point for shape in shapes]


def draw_shadow(light, artworks, darkest):
    """Shadow of the player, if he is in front of the lamp. Can cover a part of a card or many cards."""
    h, w = light.shape[:2]
    size = max(w, h)
    # The border of the shadow often goes through an artwork, because this is the most difficult case
    if artworks and random.random() < SHADOW_ON_ARTWORK_SHARE:
        weights = np.array([random.random() for _ in range(4)])
        point = weights / weights.sum() @ random.choice(artworks)  # random point between the 4 corners
    else:
        point = np.array([random.uniform(0, w), random.uniform(0, h)])

    shape = random.choice(["phone", "phone", "head", "hand", "straight", "steps"])
    if shape in ("phone", "head"):
        shapes = shadow_from_above(size, point, shape == "phone")
    else:
        shapes = shadow_of_hand(size, point) if shape == "hand" else shadow_with_edge(size, point, shape == "steps")

    # Every lamp has its own shadow. Where all lamps are covered, only a bit of light from the rest of the room is left
    lamps = random.choice([1, 1, 2])
    border = round(size * 10 ** random.uniform(-2.7, -0.9)) * 2 + 1  # width of the border in pixels, sharp to very soft
    color = [random.uniform(0.8, 1.2) for _ in range(3)]  # the rest of the light often has a different color
    rest = 2 ** -random.uniform(1, darkest) * np.float32(color)
    covered = np.zeros((h, w), np.float32)
    for lamp in range(lamps):
        move = lamp * np.array([random.gauss(0, 0.15 * size), random.gauss(0, 0.15 * size)])
        mask = np.zeros((h, w), np.uint8)
        for corners in shapes:
            cv2.fillPoly(mask, [np.int32(corners + move)], 255, cv2.LINE_AA)
        covered += cv2.stackBlur(mask, (border, border)) / np.float32(255 * lamps)
    light *= 1 - covered[..., None] * (1 - np.minimum(rest, 1))


def create_light(width, height, artworks):
    """Returns the share of the light that reaches every pixel (1 = enough light), how much the phone brightens the
    photo, and how strong the noise is."""
    dark = random.random() < DARK_SHARE
    light = np.ones((height, width, 3), np.float32)
    if random.random() < (DARK_SHADOW_SHARE if dark else SHADOW_SHARE):
        draw_shadow(light, artworks, 3 if dark else 5.5)
    if random.random() < SIDE_LAMP_SHARE:
        x, y = [random.choice([-0.1, 0.5, 1.1]) for _ in range(2)]
        distance = np.hypot(np.linspace(-x, 1 - x, width)[None, :], np.linspace(-y, 1 - y, height)[:, None])
        light *= 2 ** -(distance * random.uniform(1, 3.5))[..., None].astype(np.float32)
    if random.random() < COLORED_LIGHT_SHARE:
        # Any color, from a slight tint to strong. On the whole table or only from one side
        color = np.float32(colorsys.hsv_to_rgb(random.random(), random.uniform(0.2, 0.85), 1))
        amount = np.linspace(random.choice([0, 1]), 1, width, dtype=np.float32)[None, ::random.choice([-1, 1]), None]
        light *= 1 - amount * (1 - color)
    brightening = 1
    if dark:
        room = 2 ** -random.uniform(2, 4.5)
        light *= room * np.float32([random.uniform(0.5, 1) for _ in range(3)])  # the phone misjudges the color
        if random.random() < BRIGHTENED_SHARE:
            brightening = room ** -random.uniform(0.6, 1)
    noise = 10 ** random.uniform(-0.3, 1) if dark else random.uniform(0.3, 1.5)  # dark: from 0.5 to 10
    return np.maximum(light, 2 ** -7), brightening, noise  # with less light there is nothing left of dark artworks


def take_photo(scene, light, brightening, noise):
    """The scene like a camera sees it with this light. Without noise: like a perfect camera would see it.

    Less light is not the same as smaller pixel values: dark areas lose their details first and get lost in the noise.
    So everything is calculated with the amount of light, and the phone smooths the noise afterwards."""
    amount = LIGHT_OF_PIXEL[scene] * light
    if noise:
        # Stray light in the lens: black is not really black, but often violet or blue. Very important for dark artworks
        amount += amount.mean() * random.uniform(0, 0.08) * np.float32([random.uniform(0, 2) for _ in range(3)])
        # The noise has spots of 1 to 3 pixels, because the phone smooths the pixels. Blue is the worst color
        h, w = scene.shape[:2]
        spot = random.uniform(1, 3)
        size = round(h / spot), round(w / spot), 3
        spots = np.random.default_rng(random.getrandbits(32)).standard_normal(size, np.float32)
        spots = cv2.resize(spots, (w, h), interpolation=cv2.INTER_CUBIC)
        spots *= noise / spots.std() * np.float32([1, 1, random.uniform(1, 2.5)])
        amount += spots * np.sqrt(amount * 2e-4 + 1e-6)
    photo = PIXEL_OF_LIGHT[(np.clip(amount * brightening, 0, 1) * 65535).astype(np.uint16)]
    if noise and random.random() < 0.8:  # the phone smooths more if there is more noise, so fine details get lost too
        photo = cv2.bilateralFilter(photo, 9, random.uniform(10, 40) + 8 * noise, 3)
    return photo


def is_recognizable(before, after, artworks):
    """Compares every artwork before and after noise and effects. Finds artworks that are black, bright or covered."""
    for corners in artworks:
        # Compare small gray versions without the frame of the card, so noise and blur are allowed
        straight = cv2.getPerspectiveTransform(corners, np.float32([(0, 0), (64, 0), (64, 64), (0, 64)]))
        small = [cv2.resize(cv2.cvtColor(cv2.warpPerspective(image, straight, (64, 64)), cv2.COLOR_RGB2GRAY), (16, 16),
                            interpolation=cv2.INTER_AREA).astype(float) for image in (before, after)]
        if small[1].std() < min(3, small[0].std() / 2):  # only one color left
            return False
        if np.corrcoef(small[0].ravel(), small[1].ravel())[0, 1] < MIN_SIMILARITY:
            return False
    return True


def create_image(job):
    """Creates one image and its label file. A job contains everything that was planned in advance."""
    number, folder, paths, background, preview = job  # paths: cards and backs, the last one is on top
    random.seed(number)  # same number = same image, and every process creates different images
    EFFECTS.set_random_seed(number)

    # Try layouts until no card is covered too much. The cards stay the same, so the balance is not changed
    layouts = [get_layout(path) for path in paths]
    width, height = random.choice(IMAGE_SIZES)
    while True:
        table, matrices = place_cards(layouts, width, height)
        if all_visible(paths, matrices, width, height):
            break

    # Background: lies on the table, so it gets the same perspective. It is mirrored at its borders (no black areas)
    texture = load_image(background)
    zoom = random.uniform(0.7, 2) * 3000 / texture.shape[1]
    matrix = table @ scale_and_move(zoom, random.uniform(-3000, 0), random.uniform(-3000, 0))
    photo = cv2.warpPerspective(texture, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)

    # Cards: all cards of an image have the same type of sleeve and the same light
    sleeve = random.choices([None, "glossy", "matte"], [1 - SLEEVE_SHARE, SLEEVE_SHARE * GLOSSY_SHARE,
                                                       SLEEVE_SHARE * (1 - GLOSSY_SHARE)])[0]
    light_angle = random.uniform(0, 360)
    artworks, labels = {}, []
    for path, layout, matrix in zip(paths, layouts, matrices):
        right = transform([(0, 0), (1, 0)], matrix)  # how is the card rotated in the photo?
        card_angle = math.degrees(math.atan2(*(right[1] - right[0])[::-1]))
        draw_card(photo, add_sleeve(create_card(path), layout, sleeve, light_angle - card_angle), layout, matrix)
        if path not in CLASS_IDS:
            continue  # backs get no label
        artworks[path] = transform(layout.art_box, matrix)
        corners = artworks[path] / (width, height)  # YOLO wants values between 0 and 1
        assert corners.min() >= 0 and corners.max() <= 1, f"Label outside of image {number}"
        labels.append(f"{CLASS_IDS[path]} " + " ".join(f"{value:.6f}" for value in corners.ravel()))

    # Light: the player and the lamps
    light, brightening, noise = create_light(width, height, list(artworks.values()))
    scene = photo
    if light.min() < 1:
        photo = take_photo(scene, light, brightening, 0)

    # Effects: if an artwork is not recognizable anymore, try other effects. A label on it would only confuse the AI
    finger = random.random() < FINGER_SHARE
    for _ in range(20):
        result = take_photo(scene, light, brightening, noise) if light.min() < 1 else photo.copy()
        if finger:
            draw_finger(result, min(1, light.mean() * brightening))
        result = EFFECTS(image=result)["image"]
        if is_recognizable(photo, result, artworks.values()):
            break
    else:
        result = photo  # very rare: keep the image without effects, so the cards stay equally distributed
    photo = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)

    if preview:
        for path, corners in artworks.items():
            corners = np.int32(corners)
            cv2.polylines(photo, [corners], True, (0, 0, 255), 2)
            cv2.putText(photo, path.stem, corners[0].tolist(), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imwrite(f"{folder}/images/{number:06}.jpg", photo)
    Path(f"{folder}/labels/{number:06}.txt").write_text("\n".join(labels))


# ---------------------------------------------------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------------------------------------------------
def pick_rarest(items, count, used):
    """Picks the items that were used least so far (random order if equal). So all items are used equally often."""
    picked = sorted(items, key=lambda item: (used[item], random.random()))[:count]
    used.update(picked)
    return picked


def plan_images(count, folder, first_number, preview):
    """Plans in advance which cards and background each image gets. All cards of an image are from the same edition."""
    used_cards, used_backgrounds, jobs = Counter(), Counter(), []
    editions = [[path for path in CARDS if is_deluxe(path) is deluxe] for deluxe in (False, True)]
    for number in range(first_number, first_number + count):
        card_count = 0 if random.random() < EMPTY_SHARE else random.randint(*CARDS_PER_IMAGE)
        edition = random.choices(editions, [len(cards) for cards in editions])[0]  # every card is used equally often
        paths = pick_rarest(edition, card_count, used_cards)
        backs = [path for path in BACKS if is_deluxe(path) is is_deluxe(edition[0])]
        if backs and random.random() < BACK_SHARE:
            paths += random.choices(backs, k=random.randint(*BACKS_PER_IMAGE))
        random.shuffle(paths)
        jobs.append((number, folder, paths, pick_rarest(BACKGROUNDS, 1, used_backgrounds)[0], preview))
    if count:
        amounts = [used_cards[path] for path in CARDS]
        print(f"{folder}: {count} images, every card is used {min(amounts)} to {max(amounts)} times")
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("count", type=int, help="number of images")
    parser.add_argument("--preview", action="store_true", help="draw the labels into the images")
    args = parser.parse_args()

    root = Path("preview" if args.preview else "dataset")
    if root.exists():
        raise SystemExit(f"The folder {root}/ already exists. Please delete or rename it first.")
    wrong = [path.name for path in CARDS + BACKS if get_layout(path) is None]
    if wrong or not CARDS or not BACKGROUNDS:
        raise SystemExit(f"Cards or backgrounds are missing or have the wrong size: {wrong}")

    # Training and validation are planned separately, so the cards are equally distributed in both
    random.seed(0)
    val_count = 0 if args.preview else round(args.count * VAL_SHARE)
    jobs = plan_images(args.count - val_count, root / "train", 0, args.preview)
    jobs += plan_images(val_count, root / "val", args.count - val_count, args.preview)
    for folder in {job[1] for job in jobs}:
        (folder / "images").mkdir(parents=True)
        (folder / "labels").mkdir()

    # Description of the dataset for YOLO
    names = "\n".join(f"  {class_id}: {path.stem}" for path, class_id in CLASS_IDS.items())
    (root / "cards.yaml").write_text(f"path: {root.resolve()}\ntrain: train/images\nval: val/images\nnames:\n{names}\n")

    # Create the images on all CPU cores
    with get_context("spawn").Pool() as pool:
        for done, _ in enumerate(pool.imap_unordered(create_image, jobs), start=1):
            print(f"\r{done} / {len(jobs)}", end="", flush=True)
    print()


if __name__ == "__main__":
    main()
