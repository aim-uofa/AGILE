"""Exercise custom-video frame identities, segmentation coverage and safe orchestration."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from PIL import Image

from preprocessing.prepare_video import prepare, validate_masks
from preprocessing.segment_video import propagate, validate_prompts
from preprocessing.preprocess_video import commands, run
from optimization.run_video import configuration
from preprocessing.single_hand import require_one_hand_axis


def inputs(root, count=4):
    for label in ('rgb', 'mask/hand', 'mask/object'):
        path = root/label
        path.mkdir(parents=True)
        for i in range(count):
            if label == 'rgb':
                Image.new('RGB', (24, 16), (i * 20, 0, 0)).save(path/f'{i:05d}.png')
            else:
                Image.fromarray(np.full((16, 24), 255, dtype=np.uint8)).save(path/f'{i:05d}.png')


class VideoWorkflowTests(unittest.TestCase):
    def test_extra_beta_candidates_are_rejected_before_mano_alignment(self):
        with self.assertRaisesRegex(ValueError, '10 shape coefficients'):
            require_one_hand_axis(np.zeros((3, 1, 2, 10)), 'mano_betas')
        self.assertEqual(require_one_hand_axis(np.zeros((3, 1, 10)), 'mano_betas').shape, (3, 1, 10))

    def test_selected_frames_keep_source_ids_and_mask_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); inputs(root/'source')
            result = prepare(root/'source/rgb', root/'prepared', masks=root/'source/mask', start=1, stride=2)
            self.assertEqual([f['source_frame_id'] for f in result['frames']], [1, 3])
            self.assertEqual(validate_masks(root/'prepared'), 2)
            self.assertEqual((root/'prepared/mask/hand/00001.png').read_bytes(),
                             (root/'source/mask/hand/00003.png').read_bytes())
            with self.assertRaises(FileExistsError):
                prepare(root/'source/rgb', root/'prepared')

    def test_missing_source_mask_is_not_silently_renumbered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); inputs(root/'source')
            (root/'source/mask/hand/00002.png').unlink()
            with self.assertRaisesRegex(ValueError, 'source frame 2'):
                prepare(root/'source/rgb', root/'prepared', masks=root/'source/mask')
            self.assertTrue((root/'prepared/preparation-failure.json').exists())

    def test_jpeg_names_are_compatible_without_reencoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root/'source'; source.mkdir()
            for name in ('00001.jpeg', '00003.JPG'):
                Image.new('RGB', (24, 16), (40, 60, 80)).save(source/name)
            report = prepare(source, root/'prepared', start=1, stride=2)
            self.assertEqual([f['prepared_name'] for f in report['frames']], ['00000.jpg', '00001.jpg'])
            self.assertEqual([f['source_frame_id'] for f in report['frames']], [1, 3])
            self.assertEqual(len(list((root/'prepared/rgb').glob('*.jpg'))), 2)
            for frame in report['frames']:
                self.assertEqual((source/frame['source_name']).read_bytes(),
                                 (root/'prepared/rgb'/frame['prepared_name']).read_bytes())
                self.assertEqual(frame['source_sha256'], frame['prepared_sha256'])

    def test_mixed_rgb_formats_are_rejected_before_estimators(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root/'source'; source.mkdir()
            for name in ('00000.png', '00001.jpg'):
                Image.new('RGB', (24, 16), (40, 60, 80)).save(source/name)
            with self.assertRaisesRegex(ValueError, 'one format'):
                prepare(source, root/'prepared')
            self.assertEqual(list((root/'prepared/rgb').iterdir()), [])
            self.assertTrue((root/'prepared/preparation-failure.json').exists())

    def test_rejects_color_and_nonbinary_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); inputs(root)
            Image.new('RGB', (24,16), 'white').save(root/'mask/hand/00000.png')
            with self.assertRaisesRegex(ValueError, 'single-channel'):validate_masks(root)
            Image.new('L', (24,16), 127).save(root/'mask/hand/00000.png')
            with self.assertRaisesRegex(ValueError, 'binary'):validate_masks(root)

    def test_video_decode_and_source_frame_mapping(self):
        import cv2
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source=root/'video.avi'
            writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'MJPG'),10,(24,16))
            self.assertTrue(writer.isOpened())
            for i in range(5):writer.write(np.full((16,24,3),i*30,dtype=np.uint8))
            writer.release()
            report=prepare(source,root/'frames',start=1,end=5,stride=2)
            self.assertEqual([f['source_frame_id'] for f in report['frames']],[1,3])
            self.assertEqual([f['timestamp_seconds'] for f in report['frames']],[.1,.3])

    def test_nonzero_sam_prompt_tracks_prefix_and_suffix_once(self):
        class Predictor:
            def __init__(self):self.calls=[]
            def add_new_points_or_box(self,**kw):self.calls.append(kw['obj_id'])
            def propagate_in_video(self,state,start_frame_idx,reverse):
                for i in ([2,1,0] if reverse else [2,3,4]):yield i,[2,1],['object','hand']
        p=Predictor();prompt={'frame_id':2,'hand':{'points':[[1,1]],'labels':[1]},'object':{'points':[[3,3]],'labels':[1]}}
        validate_prompts(prompt,5,(24,16))
        rows=list(propagate(p,None,prompt,5))
        self.assertEqual(p.calls,[1,2]);self.assertEqual(sorted(i for i,_ in rows),list(range(5)))
        self.assertTrue(all(m['hand']=='hand' and m['object']=='object' for _,m in rows))

    def test_prompt_outside_rgb_is_rejected(self):
        p={'frame_id':0,'hand':{'points':[[24,3]],'labels':[1]},'object':{'points':[[3,3]],'labels':[1]}}
        with self.assertRaisesRegex(ValueError,'outside'):validate_prompts(p,5,(24,16))

    def test_custom_scene_is_not_limited_to_ho3d_names(self):
        cfg=configuration('/tmp/custom_scene','/tmp/mano','/tmp/result',10)
        self.assertEqual(cfg['start_frame'],10)
        self.assertEqual(cfg['object_max_iter_per_frame'],400)
        self.assertFalse(cfg['fix_hand_rotation_to_wilor'])
        self.assertTrue(cfg['optimize_object_scale'])
        self.assertFalse(cfg['optimize_object_scale_not_aligning'])
        with self.assertRaisesRegex(ValueError,'grid'):configuration('/tmp/custom','/tmp/mano','/tmp/result',3)
        with self.assertRaisesRegex(ValueError,'non-nested'):configuration('/tmp/custom','/tmp/mano','/tmp/custom/results',0)

    def test_resume_preserves_failed_output_and_skips_unchanged_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'sequence';inputs(root)
            mesh=Path(tmp)/'mesh/object.obj';mesh.parent.mkdir();mesh.write_text('v 0 0 0\n')
            cfg={k:'/tmp/'+k for k in ['mano_model_root','wilor_path','moge_path','foundationpose_path']}
            outputs={'wilor':'wilor_raw','selection':'wilor','depth':'moge','alignment':'hand_processed','object':'object_pose'}
            plan=commands(root,mesh,cfg);calls=[]
            def fake(command,**kw):
                name=next(p['stage'] for p in plan if p['command']==command)
                calls.append(name);target=root/outputs[name];target.mkdir();(target/'output').write_text(name)
                return SimpleNamespace(returncode=1 if name=='depth' and calls.count('depth')==1 else 0)
            with patch('preprocessing.preprocess_video.subprocess.run',side_effect=fake),patch('preprocessing.preprocess_video.check_sequence',return_value={'input_contract_passed':True}):
                with self.assertRaisesRegex(RuntimeError,'depth failed'):run(root,mesh,cfg)
                run(root,mesh,cfg,resume=True)
            self.assertEqual(calls,['wilor','selection','depth','depth','alignment','object'])
            self.assertTrue((root/'.preprocessing-attempts/depth/attempt_02/previous_partial_output/output').exists())
            (root/'wilor_raw/output').write_text('changed')
            with self.assertRaisesRegex(ValueError,'output changed'):run(root,mesh,cfg,resume=True)


if __name__=='__main__':unittest.main()
