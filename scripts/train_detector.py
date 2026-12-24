"""Train the original Round 1 YOLO11m configuration, then evaluate the best weights."""
import argparse
import shutil
from pathlib import Path

from cricket_cv.files import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/roles/data.yaml'))
    parser.add_argument('--out', type=Path, default=Path('outputs/runs/detector'))
    parser.add_argument('--action', choices=['fresh', 'resume', 'evaluate'], default='fresh')
    parser.add_argument('--batch', type=int, default=32, help='32 was used on the A100')
    args = parser.parse_args()

    from ultralytics import YOLO

    out = args.out.resolve()
    best = out / 'train/weights/best.pt'
    last = out / 'train/weights/last.pt'
    if args.action == 'fresh':
        if (out / 'train').exists():
            raise ValueError('Training already exists; choose resume or evaluate')
        model = YOLO('yolo11m.pt')
        model.train(data=str(args.data.resolve()), epochs=60, patience=15, imgsz=960,
                    batch=args.batch, project=str(out), name='train', exist_ok=True,
                    hsv_h=.01, fliplr=.5, mosaic=1.0, close_mosaic=10, seed=0)
    elif args.action == 'resume':
        YOLO(str(last)).train(resume=True, data=str(args.data.resolve()))

    model = YOLO(str(best))
    assert list(model.names.values()) == ['batter', 'wicketkeeper', 'umpire', 'other']
    result = model.val(data=str(args.data.resolve()), split='test', imgsz=960, plots=True,
                       project=str(out), name='test', exist_ok=True)
    metrics = {'split': 'test', 'mAP50': float(result.box.map50),
               'mAP50-95': float(result.box.map), 'precision': float(result.box.mp),
               'recall': float(result.box.mr),
               'per_class_mAP50-95': {model.names[i]: float(v) for i, v in enumerate(result.box.maps)}}
    shutil.copy2(best, out / 'detector_round1.pt')
    write_json(out / 'detector_metrics.json', metrics)
    print(metrics)


if __name__ == '__main__':
    main()
