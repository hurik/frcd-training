# Fantasy Realms - Card Detection Model Training

Creates the training images and the model for the [Fantasy Realms App of Scoring with card
recognition](https://hurik.github.io/frcd/) ([source code of the app](https://github.com/hurik/frcd)).

There are two steps:

1. `create_images.py` creates synthetic photos of the cards. All labels are created automatically.
2. `train_nano.py` trains YOLO26 nano (oriented bounding boxes) with these images and exports the model for the app.

Only the artwork of a card is labeled, so the recognition works with every language of the game. The original cards, The
Cursed Hoard and the Deluxe Edition are supported.

This is an unofficial fan project and not connected to WizKids. It was developed with the help of
[Claude](https://claude.ai), an AI assistant by Anthropic.

![Six training images with cards on a table, the artworks are marked with red boxes](docs/images/training_images.jpg)

*Training images with the labels drawn into them (`--preview`). The backs of the cards have no label. All cards in the
pictures of this file are drawn placeholders, not cards of the game.*

## Files

| Path | Content |
|---|---|
| `sources/cards/` | scan of each card, the file name is the id of the card in the app (`FR01.png`, `CH24.png`, ...), cards of the Deluxe Edition with a `D` at the end (`FR01D.png`, `CH24D.png`, ...) |
| `sources/backs/` | backs of the cards, get no label (`.png`, optional), also with a `D` at the end for the Deluxe Edition |
| `sources/backgrounds/` | pictures of tables (`.jpg`) |
| `create_images.py` | creates `dataset/` |
| `real_images/` | real photos of cards, only for testing and never used for the training |
| `docs/images/` | pictures of this file |
| `train_nano.py` | trains and exports the model, the results are in `runs/` |

The artworks are copyrighted by WizKids and not part of this project, so you have to add your own scans. Do not publish
`sources/cards/`, `sources/backs/`, `dataset/` or `preview/`.

## Card scans

One `.png` file for each card in `sources/cards/`, front side only. The size decides which type of card it is, so it has
to be exact:

| | Normal cards | Cursed items |
|---|---|---|
| Ids | `FR01` to `FR54`, `FR55P`, `CH01` to `CH23` | `CH24` to `CH47` |
| Ids of the Deluxe Edition | `FR01D` to `FR55D`, `CH01D` to `CH15D` | `CH24D` to `CH47D` |
| Format | portrait | landscape, artwork on the left |
| Size (width x height) | 731 x 1022 pixels | 1022 x 731 pixels |
| Artwork that is recognized (left, top to right, bottom) | (90, 170) to (640, 568) | (60, 130) to (480, 545) |
| Artwork of the Deluxe Edition | (142, 57) to (680, 570) | (142, 51) to (494, 676) |

All positions are in pixels from the top left corner.

![Size of the four types of cards and position of the artwork](docs/images/card_layouts.png)

- **Straight and upright**, not rotated or tilted.
- **Cropped to the edge of the card**, without background around it. The artwork has to be at the same position on every
  card of the same type. A few pixels do not matter.
- **Evenly lit**, without reflections, shadows or sleeves. The script adds all of this itself. A flatbed scanner works
  best.
- **Any language.** The text is not used, so different languages can be mixed. One scan per card is enough.

### Deluxe Edition

The Deluxe Edition has other artworks, so its cards are separate classes. The file name is the id of the same card in the
app with a `D` at the end: `CH28D.png` is the Crystal Ball of the Deluxe Edition.

- Cards that are replaced by The Cursed Hoard exist only once in the Deluxe Edition. They use the id of the base game, for
  example `FR08D` for the Great Flood. The app selects the right version.
- Both Bell Towers have the same artwork, so there is only `FR03D`.
- All cards of a training image are from the same edition. Every artwork is used equally often.

### Backs of the cards

The draw pile is often in the photo too. So the backs also lie on the table in 30 % of the images (`BACK_SHARE`), but
without a label. This way the model learns to ignore them.

- The backs are in `sources/backs/` and need the same sizes as the cards: 731 x 1022 or 1022 x 731 pixels.
- The file names do not matter, only the backs of the Deluxe Edition have to end with a `D` (`cardsD.png`). A back is only
  used together with cards of the same edition.
- The title on the back depends on the language. Use backs of several languages if you have them, and one without a title,
  so the model does not depend on the language.
- Several pictures of the same back with other colors or other light are also useful.

### Backgrounds

Pictures of empty tables as `.jpg` files in `sources/backgrounds/`, for example wood, cloth or a playmat.

- The more different ones, the better. About 20 are a good start.
- They should show the surface from above, without cards or other objects.
- About 2000 pixels wide is enough, bigger pictures are made smaller.
- They are turned, tilted and mirrored at the borders, so every size and format works.

### What is used from the scans

| Part | Normal cards | Cursed items | Use |
|---|---|---|---|
| Artwork | picture below the title | picture of the item on the left page | is **recognized**, only this area gets a label |
| Everything else | title, number, color, text, frame | title, number, text, book pages | only decoration |

For every image the artwork is cut out and put into the frame of a random other card of the same type. So an island can
have the title and the color of a dragon. This way the model only learns the artwork and ignores title, number, color and
text. This is why it works with every language.

![The artwork of one card is put into the frame of another card](docs/images/artwork_swap.png)

- **Normal cards:** the artwork is not cut out as a simple rectangle. The outline leaves out the end of the red title
  ribbon at the top right and follows the curved frame at the bottom.
- **Cursed items:** the artwork is cut out as a rectangle. It includes the golden frame around the item, but not the
  number below it.

- **Deluxe Edition:** the artwork also covers the frame, so everything above the title is cut out, except the number and
  the suit on the left.

The sizes and positions are defined in `LAYOUTS` in `create_images.py`. For scans with another size or cards with another
design, add a new `Layout` there. Check the result with `python create_images.py 30 --preview`: the red boxes have to fit
exactly around the artworks.

## Requirements

- Linux, Windows or macOS with Python 3.10 or newer
- For the training a graphics card is strongly recommended (NVIDIA with 12 GB of memory or more, with 8 GB use a
  smaller `batch`). It also works without one, but takes much longer
- Free disk space: up to 7 GB for the Python environment and about 0.6 GB for every 1,000 images, so about
  60 GB for 100,000 images

## Installation

Run all commands in the folder of this file. Create a Python environment, so nothing else on your computer is changed:

```bash
python3 -m venv env
```

If `python3` does not exist (Windows), use `python`. On Debian and Ubuntu the package `python3-venv` may be missing.

Activate the environment. This has to be repeated in every new terminal:

| System | Command |
|---|---|
| Linux, macOS | `source env/bin/activate` |
| Windows (PowerShell) | `env\Scripts\Activate.ps1` |

**Windows with NVIDIA graphics card only:** install PyTorch first, because the default version does not use the graphics
card there. Get the command for your system from https://pytorch.org/get-started/locally/

Install the packages:

```bash
pip install ultralytics albumentations==2.0.8 onnx onnxslim onnxruntime
```

Check which device can be used for the training:

```bash
python -c "import torch; print('NVIDIA:', torch.cuda.is_available(), ' Apple:', torch.backends.mps.is_available())"
```

`train_nano.py` uses the first NVIDIA graphics card (`device=0`). Change this line if you have something else:

| Hardware | Setting |
|---|---|
| first NVIDIA graphics card | `device=0` |
| several NVIDIA graphics cards | `device=[0, 1]` |
| Apple M1 or newer | `device="mps"` |
| no graphics card | `device="cpu"` |

## 1. Create the images

Create a few images with the labels drawn into them, to see if everything looks good:

```bash
python create_images.py 30 --preview
```

They are in `preview/`. Then create the real ones:

```bash
python create_images.py 100000
```

- More images are better, but the training takes longer. About 500 images for every card in
  `sources/cards/` are a good start, so 50,000 for one edition and 100,000 for both.
- All processor cores are used. 10 % of the images are used for the validation.
- An existing `dataset/` or `preview/` is never overwritten. Delete or rename the folder first.
- All settings (tilt, shadows, sleeves, reflections, ...) are at the top of `create_images.py`.

## 2. Train

Start with a test of one epoch. It shows if everything works and how long an epoch takes on your computer:

```bash
python train_nano.py 1
```

Then start the full training. It has up to 50 epochs and stops earlier if there is no improvement. For another number of
epochs, write it behind the command like in the test:

```bash
python train_nano.py
```

As an example: with these 100,000 images, an NVIDIA RTX A4000 needs about 23 minutes for an epoch, so about 19 hours for all 50.
It uses 8.5 GB of its memory.

If you already have a trained model, continue with it. This needs fewer epochs and also works if you added cards:

```bash
python train_nano.py 30 best.pt
```

The results are in `runs/obb/cards_n_50/`. The number at the end is the number of epochs. If the folder already exists,
another number is added, so use the path that is printed at the end of the training.

**Not enough memory** (`CUDA out of memory`): use a smaller `batch` in `train_nano.py`, for example 8 or 4.

**Continue after an interruption:**

```bash
yolo train resume model=runs/obb/cards_n_50/weights/last.pt
```

This does not export the model at the end, so export it yourself, see the next step.

**On a remote computer:** start the training in `tmux` or `screen`, so it continues if the connection is lost.

The most important values in the output, 1 would be perfect:

| Value | Meaning |
|---|---|
| P | share of the detections that are correct |
| R | share of the cards that were found |
| mAP50 | right card, position is roughly correct |
| mAP50-95 | right card, position is exactly correct |

## 3. Copy the model to the app

`train_nano.py` creates two files in `runs/obb/cards_n_50/weights/`. Copy both to `scan/model/` of the app:

- `cards.onnx`: the model
- `cards.json`: the ids of the cards in the order of the model, so both files always belong together

Only needed after an interrupted training: export them yourself.

```bash
cd runs/obb/cards_n_50/weights
yolo export model=best.pt format=onnx imgsz=1024 device=cpu
mv best.onnx cards.onnx
python -c "import json; from ultralytics import YOLO; json.dump(list(YOLO('best.pt').names.values()), open('cards.json', 'w'))"
```

## 4. Test with real photos

The photos in `real_images/` show the original cards and The Cursed Hoard in German, also with shadows, reflections and in
dark rooms. You can add your own. If you want to publish them, make sure that they do not contain a GPS position. Many
phones save it in every photo.

Run this in the folder of this file:

```bash
yolo predict model=runs/obb/cards_n_50/weights/best.pt source=real_images imgsz=1024
```

The photos with the found cards are saved in the folder that is printed at the end.

## New cards

1. Add the scan to `sources/cards/`, see [Card scans](#card-scans). The file name is the id of the card in the app.
2. Create new images and train again. You can continue with your old model, see [Train](#2-train).
3. Copy the new `cards.onnx` and the new `cards.json` to the app. Never copy only one of them, because the order of the
   cards changes with every new card.

## License

This project is licensed under [AGPL-3.0](LICENSE), because the training uses
[Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) (AGPL-3.0). This also applies to the trained model and the
app that uses it.

Fantasy Realms and its artworks belong to WizKids. The license does not include them, also not the cards on the photos in
`real_images/`.
