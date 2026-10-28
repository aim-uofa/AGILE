"""Create single-hand/object masks with SAM2 and explicit point prompts."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from preprocessing.prepare_video import digest, validate_frames, validate_masks


def validate_prompts(prompts, count, size):
    if set(prompts) != {'frame_id', 'hand', 'object'}:
        raise ValueError('Prompts must contain frame_id, hand and object only')
    frame = prompts['frame_id']
    if not isinstance(frame, int) or isinstance(frame, bool) or not 0 <= frame < count:
        raise ValueError('Prompt frame_id is outside the prepared sequence')
    width, height = size
    for label in ('hand', 'object'):
        prompt = prompts[label]
        if set(prompt) != {'points', 'labels'}:
            raise ValueError(f'{label} must contain points and labels')
        points = np.asarray(prompt['points'], dtype=np.float32)
        labels = np.asarray(prompt['labels'])
        if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0 or labels.shape != (len(points),):
            raise ValueError(f'Invalid point/label shapes for {label}')
        if not np.isfinite(points).all() or not np.isin(labels, [0, 1]).all() or not np.any(labels == 1):
            raise ValueError(f'{label} needs finite points and at least one positive label')
        if np.any(points < 0) or np.any(points[:, 0] >= width) or np.any(points[:, 1] >= height):
            raise ValueError(f'{label} point outside the original RGB image')
    return frame


def propagate(predictor, state, prompts, count):
    """Track both directions so a nonzero prompt frame never omits a prefix."""
    seed = prompts['frame_id']
    for object_id, label in ((1, 'hand'), (2, 'object')):
        predictor.add_new_points_or_box(inference_state=state, frame_idx=seed, obj_id=object_id,
                                       points=np.asarray(prompts[label]['points'], dtype=np.float32),
                                       labels=np.asarray(prompts[label]['labels'], dtype=np.int32))
    seen = set()
    for reverse in ([False, True] if seed else [False]):
        for frame_id, object_ids, logits in predictor.propagate_in_video(
                state, start_frame_idx=seed, reverse=reverse):
            if frame_id in seen:
                continue
            if not 0 <= frame_id < count or set(object_ids) != {1, 2}:
                raise ValueError('SAM2 returned unexpected frame or object IDs')
            seen.add(frame_id)
            yield frame_id, {label: logits[list(object_ids).index(i)]
                             for i, label in ((1, 'hand'), (2, 'object'))}
    if seen != set(range(count)):
        raise ValueError(f'SAM2 did not return every frame: missing {sorted(set(range(count)) - seen)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence-dir', type=Path, required=True)
    parser.add_argument('--prompts', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--model-config', default='configs/sam2.1/sam2.1_hiera_l.yaml')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    root = args.sequence_dir.resolve(strict=True)
    frames, size = validate_frames(root)
    prompts = json.loads(args.prompts.read_text())
    validate_prompts(prompts, len(frames), size)
    if (root / 'mask').exists():
        raise FileExistsError('Masks already exist; use a fresh sequence to retain prior masks')
    checkpoint = args.checkpoint.resolve(strict=True)
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    predictor = build_sam2_video_predictor(args.model_config, str(checkpoint), device=args.device)
    # SAM2's image-directory reader expects JPEG. Preserve the original RGB files.
    with tempfile.TemporaryDirectory(prefix='agile-sam2-') as temporary, torch.inference_mode():
        for index, path in frames.items():
            with Image.open(path) as image:
                image.convert('RGB').save(Path(temporary) / f'{index:05d}.jpg', quality=100, subsampling=0)
        state = predictor.init_state(video_path=temporary, offload_video_to_cpu=True)
        for label in ('hand', 'object'):
            (root / 'mask' / label).mkdir(parents=True)
        for index, masks in propagate(predictor, state, prompts, len(frames)):
            for label, logits in masks.items():
                mask = (logits.detach().float().cpu().numpy().squeeze(0) > 0).astype(np.uint8) * 255
                if mask.shape != (size[1], size[0]):
                    raise ValueError('SAM2 mask resolution differs from original RGB')
                Image.fromarray(mask).save(root / 'mask' / label / f'{index:05d}.png')
    validate_masks(root)
    report = {'model_config': args.model_config, 'checkpoint_sha256': digest(checkpoint),
              'prompts': prompts, 'frames': len(frames), 'torch_version': torch.__version__,
              'rgb_sha256': {str(i): digest(p) for i, p in frames.items()},
              'temporary_rgb_encoding': 'JPEG quality=100 subsampling=0',
              'review': 'Inspect masks and occlusions before preprocessing; no accuracy claim from file checks'}
    (root / 'segmentation.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
