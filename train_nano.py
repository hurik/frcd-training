"""
Trains YOLO26 nano (oriented bounding boxes) with the images of create_images.py and exports the model for the app.

Install:   pip install ultralytics onnx onnxslim onnxruntime
Usage:     python train_nano.py 1               short test: 1 epoch, shows how long an epoch takes
           python train_nano.py                 full training with up to 50 epochs
           python train_nano.py 30 best.pt      continue with an older model, also if there are new cards
"""
import json
import sys
from pathlib import Path

from ultralytics import YOLO

if __name__ == "__main__":  # needed on Windows, because the images are loaded by several processes
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    start = sys.argv[2] if len(sys.argv) > 2 else "yolo26n-obb.pt"  # pretrained nano model, is downloaded automatically

    model = YOLO(start)
    model.train(
        data="dataset/cards.yaml",  # created by create_images.py
        epochs=epochs,
        patience=20,  # stop if there is no improvement for 20 epochs
        imgsz=1024,
        batch=16,  # use a smaller number if the memory of the graphics card is too small
        device=0,  # first graphics card, see README.md for other hardware
        fliplr=0,  # never mirror the cards
        mosaic=0,  # do not combine 4 images to one, this would make the cards even smaller
        name=f"cards_n_{epochs}",
    )

    # Export the best model for the app, and the names of the cards in the order of the model
    best = Path(model.trainer.best)
    exported = Path(YOLO(best).export(format="onnx", imgsz=1024, device="cpu"))
    names = YOLO(best).names
    best.with_name("cards.json").write_text(json.dumps([names[number] for number in sorted(names)]))
    print("Files for the app:", exported.replace(best.with_name("cards.onnx")), "and", best.with_name("cards.json"))
