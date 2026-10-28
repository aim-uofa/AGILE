"""Optimize a prepared single-hand video without dataset-specific scene names."""
import argparse
import dataclasses
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def configuration(data_dir, mano_root, output, contact_frame, config=None, end_frame=-1, interval=None):
    from optimization.config.config import Config
    values = json.loads(Path(config or PROJECT/'configs/inthewild.json').read_text())
    unknown = set(values) - {f.name for f in dataclasses.fields(Config)}
    if unknown:
        raise ValueError(f'Unknown optimizer configuration keys: {sorted(unknown)}')
    if {'data_dir', 'result_dir', 'mano_model_path', 'start_frame'} & set(values):
        raise ValueError('Pass input/output paths and contact frame through the command line')
    if interval is not None:
        values.update(hold_mode=True, hold_mode_interval=interval)
    stride = values.get('hold_mode_interval', 5) if values.get('hold_mode') else 1
    if not isinstance(stride, int) or stride < 1 or contact_frame < 0 or contact_frame % stride:
        raise ValueError('Contact frame must be nonnegative and on the selected sampling grid')
    if end_frame != -1 and end_frame <= contact_frame:
        raise ValueError('end-frame must exceed contact-frame (or be -1)')
    data, output = Path(data_dir).expanduser().resolve(), Path(output).expanduser().resolve()
    if data == output or data in output.parents or output in data.parents:
        raise ValueError('Input and output must be separate, non-nested directories')
    values.update(data_dir=str(data), mano_model_path=str(Path(mano_root).expanduser().resolve()),
                  result_dir=str(output), start_frame=contact_frame, end_frame=end_frame)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--mano-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--contact-frame', type=int, required=True, help='Prepared frame ID with useful hand/object contact')
    parser.add_argument('--end-frame', type=int, default=-1, help='Exclusive prepared frame bound')
    parser.add_argument('--interval', type=int, help='Override the sampling interval')
    parser.add_argument('--config', type=Path, default=PROJECT/'configs/inthewild.json')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    values = configuration(args.data_dir, args.mano_root, args.output, args.contact_frame,
                           args.config, args.end_frame, args.interval)
    if args.dry_run:
        print(json.dumps(values, indent=2))
        return
    if args.output.exists():
        raise FileExistsError('Use a new output directory; prior runs will be preserved')
    for name in ('mano_config.yaml', 'mano_hand.obj', 'finger_vertices_mask.npz'):
        if not (args.mano_root/name).is_file():
            raise FileNotFoundError(args.mano_root/name)
    if not (args.data_dir/'camera_data.npz').exists():
        from preprocessing.check_inputs import check_sequence
        from preprocessing.layout import object_pose_directory
        check_sequence(args.data_dir, object_pose_directory(args.data_dir))
    from optimization.config.config import Config
    from optimization.pipelines.trainer import Runner
    Runner(Config(**values)).train()


if __name__ == '__main__':
    main()
