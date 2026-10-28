"""Extract a custom video or copy selected frames, retaining their source identities."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from PIL import Image
import numpy as np

from preprocessing.check_inputs import frame_files
from preprocessing.single_hand import single_hand_mask_directory


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_frames(sequence):
    frames = frame_files(Path(sequence) / 'rgb', {'.png', '.jpg', '.jpeg'})
    if not frames or sorted(frames) != list(range(len(frames))):
        raise ValueError('Prepared RGB frames must be numbered consecutively from zero')
    sizes = []
    for index in sorted(frames):
        with Image.open(frames[index]) as image:
            sizes.append(image.size)
    if len(set(sizes)) != 1:
        raise ValueError('All selected frames must have the same resolution')
    return frames, sizes[0]


def validate_masks(sequence):
    root = Path(sequence)
    frames, size = validate_frames(root)
    single_hand_mask_directory(root / 'mask')
    for label in ('hand', 'object'):
        masks = frame_files(root / 'mask' / label, {'.png'})
        if set(masks) != set(frames):
            raise ValueError(f'{label} masks and RGB frame IDs differ')
        for path in masks.values():
            with Image.open(path) as image:
                array = np.asarray(image)
                if image.size != size or array.ndim != 2:
                    raise ValueError(f'Expected a single-channel mask at RGB resolution: {path}')
                if not set(np.unique(array)).issubset({0, 1, 255}):
                    raise ValueError(f'Expected a binary mask: {path}')
    return len(frames)


def prepare(source, output, *, masks=None, start=0, end=-1, stride=1):
    source, output = Path(source).resolve(strict=True), Path(output).resolve()
    if start < 0 or stride < 1 or (end != -1 and end <= start):
        raise ValueError('Require start >= 0, stride >= 1, and end > start (or -1)')
    if output.exists():
        raise FileExistsError(f'Use a new output directory: {output}')
    if source.is_dir() and (source == output or source in output.parents):
        raise ValueError('Output must be outside the source frame directory')
    mask_files = None
    if masks is not None:
        masks = Path(masks).resolve(strict=True)
        single_hand_mask_directory(masks)
        mask_files = {label: frame_files(masks / label, {'.png'}) for label in ('hand', 'object')}
    frames = []
    (output / 'rgb').mkdir(parents=True)
    try:
        if source.is_dir():
            files = frame_files(source, {'.png', '.jpg', '.jpeg'})
            selected = [i for i in sorted(files) if i >= start and (end == -1 or i < end)
                        and (i - start) % stride == 0]
            formats = {'.jpg' if files[i].suffix.lower() == '.jpeg' else files[i].suffix.lower()
                       for i in selected}
            if len(formats) > 1:
                raise ValueError('Selected RGB frames must use one format: PNG or JPEG, not a mixture')
            for index in selected:
                path = files[index]
                suffix = '.jpg' if path.suffix.lower() == '.jpeg' else path.suffix.lower()
                target = output / 'rgb' / f'{len(frames):05d}{suffix}'
                shutil.copy2(path, target)
                frames.append({'frame_id': len(frames), 'source_frame_id': index,
                               'source_name': path.name, 'source_sha256': digest(path),
                               'prepared_name': target.name, 'prepared_sha256': digest(target)})
            source_info = {'kind': 'frames', 'path': str(source)}
        else:
            import cv2
            capture = cv2.VideoCapture(str(source))
            if not capture.isOpened():
                raise ValueError(f'Cannot open video: {source}')
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            index = 0
            try:
                while end == -1 or index < end:
                    ok, image = capture.read()
                    if not ok:
                        break
                    if index >= start and (index - start) % stride == 0:
                        target = output / 'rgb' / f'{len(frames):05d}.png'
                        if not cv2.imwrite(str(target), image):
                            raise OSError(f'Could not save frame: {target}')
                        frames.append({'frame_id': len(frames), 'source_frame_id': index,
                                       'timestamp_seconds': index / fps if np.isfinite(fps) and fps > 0 else None,
                                       'prepared_name': target.name, 'prepared_sha256': digest(target)})
                    index += 1
            finally:
                capture.release()
            source_info = {'kind': 'video', 'path': str(source), 'sha256': digest(source),
                           'fps': fps if np.isfinite(fps) and fps > 0 else None}
        if not frames:
            raise ValueError('The selected range contains no decoded frames')
        validate_frames(output)
        if mask_files is not None:
            for label, files in mask_files.items():
                (output / 'mask' / label).mkdir(parents=True)
                for frame in frames:
                    source_id = frame['source_frame_id']
                    if source_id not in files:
                        raise ValueError(f'Missing {label} mask for source frame {source_id}')
                    path = files[source_id]
                    shutil.copy2(path, output / 'mask' / label / f"{frame['frame_id']:05d}.png")
                    frame.setdefault('mask_sha256', {})[label] = digest(path)
            validate_masks(output)
        report = {'schema_version': 1, 'dataset': 'custom', 'source': source_info,
                  'selection': {'start': start, 'end_exclusive': end, 'stride': stride},
                  'frames': frames}
        (output / 'frames.json').write_text(json.dumps(report, indent=2) + '\n')
        return report
    except Exception as exc:
        (output / 'preparation-failure.json').write_text(json.dumps({'error': str(exc)}, indent=2) + '\n')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Video file or directory of numeric RGB frames')
    parser.add_argument('--output', type=Path, required=True, help='New sequence directory')
    parser.add_argument('--masks', type=Path, help='Existing hand/ and object/ PNG masks, indexed by source frame ID')
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--end-frame', type=int, default=-1, help='Exclusive source frame bound')
    parser.add_argument('--stride', type=int, default=1)
    args = parser.parse_args()
    report = prepare(args.source, args.output, masks=args.masks, start=args.start_frame,
                     end=args.end_frame, stride=args.stride)
    print(json.dumps({'output': str(args.output), 'frames': len(report['frames'])}, indent=2))


if __name__ == '__main__':
    main()
