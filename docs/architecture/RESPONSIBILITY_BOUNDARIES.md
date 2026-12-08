# Module responsibilities and boundaries

`scripts/main.py` dispatches tasks; `scripts/config.py` contains shared defaults. Keep business decisions in orchestration modules and model math in their owning modules.

| Module | Owns | Must not do |
| --- | --- | --- |
| `scripts/data/io_utils.py` | Find and read source images; JSON, hashes, timestamps | Choose a reference or alter class identities |
| `scripts/selection/selector.py` | Fix a reference; sample distinct same-letter targets | Load models or change a selected reference after failure |
| `scripts/hand_utils/hand_pose.py` | MediaPipe IMAGE calls, serialized landmarks, full-image 200-to-256 geometry, saved pose and truth assets | Select targets, generate images, crop hands or add hidden padding |
| `scripts/hand_utils/reference_segmentation.py` | One reference-only MobileSAM mask and white condition | Segment targets or generated images |
| `scripts/foundhand_generator/foundhand_adapter.py` | Right/left 42-point layout and Gaussian heatmaps | Choose letter identities |
| `scripts/foundhand_generator/foundhand_runner.py` | Load weights, cache reference, sample diffusion, return RGB | Read target truth pixels or overwrite them |
| `scripts/pipeline` and `scripts/generated_test` | Orchestrate current image tasks and persistent run states | Duplicate detector, heatmap, or model implementations |
| `scripts/classifier` | Fixed split, ResNet18 training, frozen evaluation, paired metrics | Select a checkpoint using test or retrain during frozen evaluation |
| `scripts/pose_audit`, `scripts/keypoint_rerun` | Read saved cases or run explicitly named error experiments | Rewrite the original split or silently change FoundHand controls |
| `scripts/reference_sweep` | Choose extra reference sets by a fixed seeded rule, sequence their generation/evaluation runs, compare sets on shared targets | Pick references from classifier results, change seed/steps/CFG between sets, or reimplement generation and evaluation |
| `scripts/report` | Human-readable results (JSON, PDF, PNG) from saved data | Change raw generated pixels or sample identities |

## Data ownership

The reference is fixed for one run and stored in its manifest. Targets retain their original IDs even when detection fails. The original source pixels supply detection and truth, while FoundHand's target condition receives only pose/heatmap data. MobileSAM prepares the reference condition once and is released before diffusion. FoundHand output is saved as raw RGB, with no per-image background mask. Each new run uses a unique timestamped folder and preserves earlier results.

The original and generated classifier predictions must be joined by the same `sample_id`. Report planned targets, detection failures, generated outputs, and classifier accuracy using their correct denominators. The 5,711 successful generated images are a subset of 7,774 planned targets; the 2,063 detection failures never enter the 5,711-image classifier accuracy.

## Failure behavior and coordinates

An invalid dataset path or reference stops the affected run with a recorded error. A target failure is recorded without pretending that an image was generated. A resumed saved run keeps its original references, sampling settings, and target identities. Points are `(42, 2)` float32 pixel coordinates for a 256 x 256 model image, with zero-filled missing hand slots; heatmaps are `(42, 32, 32)`. Color-space changes between OpenCV BGR and model RGB are explicit.

Preserve original data, model weights, old output, and backup copies when modifying source code.
