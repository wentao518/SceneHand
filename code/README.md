# Hand Trajectory Animation Pipeline

M0 provides the project skeleton, validated RGB-D sample loading, a unified
DashScope/local backend client interface, metadata counters, and synthetic test
sample generation. Model inference and rendering are intentionally deferred to
later milestones.

## Environment

- Python 3.10
- Input RGB: `1280x720` or `1920x1080`, 8-bit JPEG
- Input depth: aligned single-channel 16-bit PNG in millimeters
- API key: `DASHSCOPE_API_KEY` (only required with `--backend api` when a model
  call is made)

Each sample directory currently uses these provisional filenames:

```text
rgb.jpg
depth.png
intrinsics.json
instruction.txt
```

When the real dataset naming is known, update only `FILE_PATTERNS` in
`code/common/data_io.py`.

## M0 smoke test

```bash
python -m code.common.make_fake_sample \
  --output_dir ./test_data/sample_01 --width 1280 --height 720
python run_all.py \
  --input_dir ./test_data --output_dir ./results --backend local
```

M0 prints each input shape and dtype and writes `results/metadata.json`. It does
not invoke local models or render video.

## Known limitations

- In scenes not dominated by a tabletop, such as doors, walls, or hanging
  objects, RANSAC may fit a non-horizontal plane. M3 constraints must clamp the
  object's minimum plane clearance to zero or above; this is not corrected in M1.
