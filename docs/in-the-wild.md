# Reconstruct your own video

Start with a monocular RGB recording of one hand interacting with a rigid object. Supply hand and object masks or annotate points for SAM2. You can use an existing textured object mesh or generate one from the video. No ground-truth poses are required.

Run the commands from the AGILE repository root and replace `/ABS/...` with your own absolute paths. Use the same sequence directory for the frames, masks and preprocessing outputs. The optimizer reads that directory and writes the reconstruction to a separate location.

## 1. Install the tools

Install the optimization environment, the licensed MANO assets and the DINOv3 checkpoint. Then install the WiLoR, MoGe and FoundationPose forks in their own Conda environments. [Optimization setup](installation.md#optimization-environment) · [Preprocessing dependencies](../preprocessing/README.md#dependencies)

For automatic mask propagation, install [SAM2](https://github.com/facebookresearch/sam2#installation) in its own Conda environment and download a matching SAM 2.1 checkpoint. The adapter uses `build_sam2_video_predictor`, point prompts and bidirectional video propagation. It was checked against SAM2 commit `2b90b9f5ceec907a1c18123530e92e794ad901a4`; follow that checkout's dependency requirements.

```bash
conda create -n sam2 python=3.10 pip -y
conda activate sam2
git clone https://github.com/facebookresearch/sam2.git external/sam2
git -C external/sam2 checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
python -m pip install --no-user -e ./external/sam2
```

Download a checkpoint using SAM2's instructions and match `--model-config` to its size. The command below uses Hiera Large. If you already have masks, continue directly to frame preparation.

## 2. Prepare frames and masks

Extract the frames into a new directory. If you already have masks, add `--masks /ABS/masks` to this command on the first run. That directory must contain `hand/` and `object/` PNGs indexed by **source frame ID**. Supply single-channel binary masks at RGB resolution.

```bash
conda activate agile-optim
python -m preprocessing.prepare_video \
  --source /ABS/video.mp4 --output /ABS/work/my-video
```

The output contains `rgb/00000.png`, consecutive prepared frame IDs and `frames.json`, which records source frame IDs, timestamps when available and checksums. Optional `--start-frame`, `--end-frame` (exclusive) and `--stride` select a clip. The same command accepts a directory of numerically named images. Use either PNG or JPEG for all selected frames; mixed formats are rejected. Existing images are copied without re-encoding, with `.jpeg` normalized to `.jpg` for downstream compatibility.

Supplied masks are copied into `mask/hand/` and `mask/object/`. If you supplied them, continue to step 3.

To create masks with SAM2, copy the [point prompt template](../configs/video-prompts.example.json) to a local file. Set `frame_id` to a prepared frame ID and enter `(x, y)` coordinates at the original image resolution. Use `1` for foreground and `0` for background. Include at least one foreground point for the selected hand and one for the object.

```bash
conda activate sam2
python -m preprocessing.segment_video \
  --sequence-dir /ABS/work/my-video \
  --prompts /ABS/prompts.json \
  --checkpoint /ABS/sam2.1_hiera_large.pt \
  --model-config configs/sam2.1/sam2.1_hiera_l.yaml
```

This writes `mask/hand/`, `mask/object/` and `segmentation.json`. Tracking covers both sides of a nonzero prompt frame. Original RGB files are retained; SAM2 reads temporary high-quality JPEGs. Review the masks around occlusions and fast motion. To revise prompts, prepare a new sequence directory; existing masks are never overwritten.

## 3. Generate or supply the object

Choose views that show different sides of the object and use the paper's VLM/API route, Codex-assisted generation or Codex procedural geometry. You can also supply an existing textured mesh. Keep the selected OBJ, its MTL and the referenced texture files together for preprocessing. [Object generation routes](../generation/README.md#choose-a-route)

## 4. Estimate and align the inputs

Copy the [preprocessing configuration template](../configs/preprocessing-video.example.json) to a local file. Set the tool paths, MANO directory and Conda environment names. Use paths without spaces or shell characters for the sequence, mesh and FoundationPose checkout. Keep the CUDA compiler settings active in this shell so FoundationPose can build its rendering extension. [CUDA setup](installation.md#optimization-environment)

```bash
conda activate agile-optim
python -m preprocessing.preprocess_video \
  --sequence-dir /ABS/work/my-video \
  --mesh /ABS/generated/textured_mesh.obj \
  --config /ABS/preprocessing.local.json
```

The command runs these stages in order. All outputs are relative to the prepared sequence directory.

| Stage | Output |
| --- | --- |
| WiLoR and hand selection | `wilor_raw/` contains detections. `wilor/` contains the hand selected using the supplied hand mask. |
| MoGe depth estimation | `moge/` contains depth maps, validity masks and camera intrinsics. |
| Hand/depth alignment | `hand_processed/` contains the MANO hand vertices and joints aligned to depth, together with the alignment transforms. |
| FoundationPose object initialization | `object_pose/` contains the prepared mesh, object-to-camera poses and scale estimates. |

The final check writes `preprocessing.json`. Pass the whole sequence directory to the optimizer. Use `--dry-run` on the preprocessing command to inspect the stage commands.

After a dependency or resource failure, inspect the stage log and rerun with `--resume`. Completed stages are reused only when their checksums and input settings match. Previous partial outputs and logs remain under `.preprocessing-attempts/`. Input or configuration changes require a fresh prepared directory.

MoGe downloads its public model on first use. On a server without Hugging Face access, prepare a cache for `Ruicheng/moge-2-vitl-normal` beforehand, set `HF_HUB_CACHE` to that cache's `hub/` directory and set `HF_HUB_OFFLINE=1`. The model must already be present; offline mode does not download missing weights. You can then resume an interrupted download stage without repeating completed estimators.

Legacy inputs with multiple shape candidates inside a selected hand's `mano_betas` are rejected explicitly. Re-establish the correct hand selection or regenerate WiLoR output; flattening or truncating candidates can change the hand geometry.

## 5. Optimize and view

Choose a **prepared frame ID** where the hand and object are visible and in contact. Replace `0` below with that ID. The default preset samples every fifth prepared frame, so choose a multiple of five or pass `--interval 1` to track every frame. Choose a new output directory outside the prepared sequence.

```bash
conda activate agile-optim
export DINO_MODEL_PATH=/ABS/dinov3-vitl16-pretrain-lvd1689m
python -m optimization.run_video \
  --data-dir /ABS/work/my-video --mano-root /ABS/MANO \
  --config configs/inthewild.json \
  --contact-frame 0 --output /ABS/results/my-video
```

The [optimization preset](../configs/inthewild.json) fits object scale during initial alignment, fixes it for tracking and optimizes hand rotation. Tracking runs forward from the contact frame by default. To include earlier frames, set `bidirectional_optimization` to `true` in a copy of the preset and pass it with `--config`. Add `--dry-run` to inspect the effective settings.

The optimizer writes native geometry under `aligned/`. Package the result and open it in the viewer.

```bash
python -m scripts.vis.pack_result \
  --data-dir /ABS/results/my-video/aligned --output /ABS/results/my-video-bundle
python -m scripts.vis.run_viser_hoi \
  --data-dir /ABS/results/my-video-bundle --port 8090
```

Open `http://127.0.0.1:8090`. The bundle includes geometry, meshes, frame images and asset checksums. Use `frames.json` in the prepared sequence to map result frame IDs back to the source. [Viewer and export options](../optimization/README.md#export-and-visualize)

## Check the reconstruction

Compare the reconstructed silhouettes and hand–object contact with the RGB frames at the start, around occlusions and near the end. If the object drifts, inspect the masks and initial pose. If the optimization log reports rasterizer bin overflow, also check the mesh size in `aligned/object_assets.json`.

The workflow has been verified from video input through geometry export and viewer loading on 124 recovered frames. Tracking drifted in the tail of that recording. The separate full-length textured MP4 export is still unverified. [Validation record](inthewild-validation.json)

[Back to the project overview](../README.md)
