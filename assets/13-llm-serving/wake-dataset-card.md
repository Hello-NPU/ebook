---
license: apache-2.0
pretty_name: Wake Egocentric 10h
task_categories:
  - robotics
tags:
  - LeRobot
  - wake
  - egocentric
  - imu
  - video
  - timeseries
  - world-models
  - manipulation
  - physical-ai
  - human-demonstrations
size_categories:
  - 1M<n<10M
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/*/*.parquet
---

# Wake Egocentric 10h

**First-person workplace video for robotics training and world models.**

**Robotics data from real work.** [Wake](https://wake.inc) is a robotics data company. We collect first-person workplace recordings and annotations for robotics companies, world-model teams and research labs. Robots learn the work we do with our hands. Wake records that work, first person, and turns it into annotated, training-ready datasets.

> "Robots learn the work we do with our hands." — Wake, [wake.inc](https://wake.inc)

This dataset is a 10.21-hour export of head-mounted, hands-free egocentric video of real work, with time-aligned inertial measurement unit (IMU) data, packaged in the [LeRobot](https://github.com/huggingface/lerobot) v3.0 format. Contributors recorded published Wake tasks on their own phones. The export contains 242 episodes, 1,102,625 frames at a nominal 30 fps, 130 tasks, 196 contributors, 43 countries and 43 capture devices.

This is human demonstration video from a head-mounted phone camera. It does not include measured robot state or robot action signals. Egocentric video records a person's view. Robot actions need separately measured signals or a justified mapping. See [What is egocentric data for robot learning?](https://wake.inc/blog/what-is-egocentric-data/) and [Robot training data](https://wake.inc/robot-training-data/).

Hand tracking is included. A hand-pose model estimated the hands in every episode from the video, and the tracked hand fills `observation.state` and `action`: 1,061,940 of 1,102,625 frames (96.3%) carry hand state, and every one of the 242 episodes has some.

## At a glance

| Item | Value | Source |
| --- | --- | --- |
| Pretty name | Wake Egocentric 10h | This card |
| Format | LeRobot v3.0 (`codebase_version` v3.0) | `meta/info.json`, `wake-delivery.json` |
| Robot type | `wake_hand` | `meta/info.json` |
| Hours | 10.21 | This card (totals below) |
| Episodes | 242 (split `train`: `0:242`) | `meta/info.json` |
| Frames | 1,102,625 | `meta/info.json` |
| Tasks | 130 | `meta/info.json` |
| Contributors | 196 | This card (totals below) |
| Countries | 43 | This card (totals below) |
| Capture devices | 43 | This card (totals below) |
| Nominal frame rate | 30 fps (each episode also stores its own `video_fps`) | `meta/info.json`; per-episode fields |
| Video | Head-mounted phone camera, 1080×1920 (height × width), H.264, no audio, not a depth map | `meta/info.json` (`observation.images.ego`) |
| IMU | Accelerometer (gravity removed, m/s²), gyroscope (rad/s), orientation quaternion; 1,079,815 of 1,102,625 frames have IMU samples | Features below; `meta/stats.json` |
| Hand tracking | Estimated from the video for all 242 episodes; 1,061,940 of 1,102,625 frames carry `observation.state` and `action` | Features below; `meta/stats.json` |
| Robot actions | Not included | [Robot training data](https://wake.inc/robot-training-data/) |
| Audio and location | No audio track and no location metadata; country and month only | Collection and consent below |
| License | [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) | This card |
| Packaged files | 492 files, 55,149,637,202 bytes (51.4 GiB) in the source export | Export manifest and file listing, 24 November 2026 |
| Export generated | 24 November 2026, 3:08 PM PT | `wake-delivery.json` field `generatedAt` (`2026-11-24T23:08:59.826Z`) |
| Access | Free public sample, downloadable directly from this page (Apache License 2.0) | This card |

## Scope of this release

This repository is a 10.21-hour sample export from Wake, licensed under Apache License 2.0. Additional hours and custom collection are licensed separately. It is a free public sample, downloadable directly from this page.

Recordings were made hands-free with a phone worn on the head, so both hands stay free and in view. Preferred capture devices are listed at [wake.inc/devices](https://wake.inc/devices/).

## How to load

This is a free public sample, downloadable directly from this page. A Hugging Face account is not required.

Download the full export (video, parquet shards and LeRobot metadata):

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="wake-inc/wake-egocentric-10h-sample",
    repo_type="dataset",
    local_dir="./wake-egocentric-10h",
)
```

The parquet shards under `data/` can also be opened with 🤗 Datasets. This loads the frame-level tables declared in the `configs` block; it does not by itself decode the MP4 files under `videos/`.

```python
from datasets import load_dataset

ds = load_dataset("wake-inc/wake-egocentric-10h-sample", split="train")
```

The file tree follows LeRobot v3.0, as recorded in `meta/info.json`. After a local download, that folder can be pointed at a LeRobot v3 loader. Confirm compatibility with your installed LeRobot version before training. On Wake's format page, LeRobot is a delivery format to scope, not a verified integration for every loader version ([Robot training data](https://wake.inc/robot-training-data/)).

## Dataset structure

```
README.md
.gitattributes
SHA256SUMS
wake-delivery.json
data/chunk-000/file-000.parquet … file-241.parquet
meta/info.json
meta/stats.json
meta/tasks.parquet
meta/episodes/chunk-000/file-000.parquet
videos/observation.images.ego/chunk-000/file-000.mp4 … file-241.mp4
```

`data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet` holds the frame-level columns. `videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4` holds the head-camera video. Checksums for the packaged files (except `.gitattributes` and `SHA256SUMS` itself) are in `SHA256SUMS`. The Hugging Face dataset viewer reads the parquet shards under `data/`; the LeRobot metadata lives under `meta/`.

## Features

- `observation.images.ego`: the head-mounted phone camera, one MP4 per episode. Frames are upright as decoded. In `meta/info.json` this video is 1080×1920 (height × width), H.264, `yuv420p`, 30 fps nominal, with no audio and no depth map.
- `observation.state` and `action` (8 floats: `u`, `v`, `d`, `qx`, `qy`, `qz`, `qw`, `grip`): the tracked hand's image position (normalized), depth, orientation quaternion and grip. A frame without hand tracking is stored as zeros and is left out of the statistics. 1,061,940 of 1,102,625 frames (96.3%) carry hand state, and every one of the 242 episodes has some.
- `observation.imu.accel` (`ax`, `ay`, `az`): linear acceleration with gravity removed, in m/s², averaged over the samples of each video frame. Gravity is split off by a low-pass filter over the raw accelerometer.
- `observation.imu.gyro` (`gx`, `gy`, `gz`): angular velocity in rad/s.
- `observation.imu.orientation` (`qx`, `qy`, `qz`, `qw`): the phone's orientation as a unit quaternion, scalar last, rotating device axes into a gravity-aligned world frame (device to world). Device axes follow the phone's platform convention (x right, y up, z out of the screen in portrait), so the back camera looks along -z.
- All three IMU features are in the axes of the phone as the delivered video shows it: where a take was turned upright by re-encoding because the phone was on its other side, its IMU is turned 180° about the optical axis to match. Frames without IMU samples are stored as zeros and are left out of the statistics. `meta/stats.json` counts 1,079,815 frames with IMU samples out of 1,102,625 total frames.
- `timestamp`: seconds from the episode's first frame (`frame_index / video_fps`).

## Totals

- Hours: 10.21
- Episodes: 242
- Frames: 1,102,625
- Tasks: 130
- Contributors: 196
- Countries: 43
- Capture devices: 43

## Tasks

| Task | Category | Episodes | Hours |
| --- | --- | ---: | ---: |
| Assemble a batch of bolt, washer, and nut sets | Commercial | 1 | 0.17 |
| Assemble sandwich platters | Commercial | 1 | 0.16 |
| Build and flatten a cardboard box | Micro tasks | 3 | 0.07 |
| Button and unbutton a shirt | Micro tasks | 9 | 0.17 |
| Cap and uncap pens | Micro tasks | 2 | 0.03 |
| Car Wash & Detail | Commercial | 2 | 0.08 |
| Change a roll or refill a dispenser | Micro tasks | 1 | 0.01 |
| Change sheets / make bed | Household | 1 | 0.06 |
| Changing Light Bulbs / Smoke Detectors | Household | 2 | 0.14 |
| Chop fruit and vegetables | Household | 1 | 0.10 |
| Clean a plate with a sponge | Micro tasks | 3 | 0.06 |
| Clean and polish a pair of leather shoes | Commercial | 1 | 0.05 |
| Clean and reinstall mechanical keyboard keycaps | Commercial | 1 | 0.06 |
| Clean and restock a shampoo station | Commercial | 1 | 0.05 |
| Clean Appliance | Household | 4 | 0.53 |
| Clean retail display shelves | Commercial | 1 | 0.10 |
| Clean the Bathroom | Household | 1 | 0.15 |
| Cleaning Out Car | Commercial | 1 | 0.09 |
| Clip a food container shut | Micro tasks | 2 | 0.02 |
| Clip a paper stack | Micro tasks | 1 | 0.01 |
| Clip and unclip papers | Micro tasks | 1 | 0.01 |
| Close a box top | Micro tasks | 1 | 0.00 |
| Coil a disconnected cable | Micro tasks | 1 | 0.01 |
| Cut paper with scissors | Micro tasks | 2 | 0.07 |
| Deal and gather playing cards | Micro tasks | 1 | 0.01 |
| Drive and remove a screw | Micro tasks | 1 | 0.01 |
| Fasten two shirt buttons | Micro tasks | 1 | 0.01 |
| Fit a paper coffee filter | Micro tasks | 1 | 0.01 |
| Flatten a towel | Micro tasks | 1 | 0.03 |
| Fold a box bottom | Micro tasks | 1 | 0.01 |
| Fold a paper funnel | Micro tasks | 2 | 0.04 |
| Fold a towel | Micro tasks | 3 | 0.04 |
| Fold and unfold a kitchen towel | Micro tasks | 9 | 0.11 |
| Folding clothes | Household | 5 | 0.40 |
| Food preparation: green beans and parsley | Household | 1 | 0.04 |
| Fridge & Pantry Audit | Household | 2 | 0.27 |
| Frost a small cake | Commercial | 1 | 0.11 |
| Gardening | Household | 2 | 0.24 |
| Gather spilled grains | Micro tasks | 1 | 0.02 |
| Hand-sand a wooden furniture component | Commercial | 1 | 0.08 |
| Hang a T-shirt | Micro tasks | 3 | 0.05 |
| Hang curtains on a rod (rings/hooks) | Household | 1 | 0.07 |
| Hang items on hooks and take them down | Micro tasks | 2 | 0.04 |
| Hanging clothes on hangers | Household | 2 | 0.17 |
| Holiday Decoration Setup | Household | 1 | 0.14 |
| Ironing clothes | Household | 1 | 0.05 |
| Join a separating zipper | Micro tasks | 2 | 0.02 |
| Leaf Raking & Bagging | Household | 2 | 0.22 |
| Loading the Laundry Machine | Household | 6 | 0.55 |
| Make a sandwich | Household | 1 | 0.05 |
| Make and shape dough | Household | 1 | 0.11 |
| Measure a dry ingredient | Micro tasks | 2 | 0.05 |
| Move a plate from a stack into a drying rack | Micro tasks | 1 | 0.01 |
| Move chosen dishes from a table onto a tray | Micro tasks | 2 | 0.02 |
| Nest two containers | Micro tasks | 2 | 0.05 |
| Open a cabinet, put a cup on a shelf and close it | Micro tasks | 2 | 0.02 |
| Open a container, put an item in and close the lid | Micro tasks | 5 | 0.08 |
| Open a drawer, put an item in and close it | Micro tasks | 3 | 0.05 |
| Open and close an empty battery compartment | Micro tasks | 2 | 0.03 |
| Pack a Room for Moving | Household | 1 | 0.16 |
| Packing a Suitcase | Household | 3 | 0.37 |
| Pair and roll socks | Micro tasks | 3 | 0.06 |
| Pair socks with a cuff fold | Micro tasks | 1 | 0.01 |
| Patch & Paint Walls | Household | 2 | 0.08 |
| Patch a punctured inner tube | Commercial | 1 | 0.07 |
| Peel a banana | Micro tasks | 2 | 0.05 |
| Peel a banana and set the fruit and peel apart | Micro tasks | 1 | 0.01 |
| Peel a mandarin | Micro tasks | 1 | 0.03 |
| Pet Feeding & Water Refresh | Household | 5 | 0.39 |
| Place a root ball in a hole | Micro tasks | 1 | 0.02 |
| Place a sticker on a mark | Micro tasks | 1 | 0.01 |
| Plug in and unplug a cable | Micro tasks | 2 | 0.02 |
| Pool cleaning | Household | 1 | 0.15 |
| Pour grains through a funnel | Micro tasks | 1 | 0.03 |
| Pour granola onto yogurt | Micro tasks | 1 | 0.01 |
| Pour water to a fill line | Micro tasks | 1 | 0.02 |
| Prepare cappuccinos | Commercial | 1 | 0.05 |
| Press buttons and flip switches | Micro tasks | 1 | 0.01 |
| Pull weeds by hand | Household | 1 | 0.04 |
| Put a liner into a bin and take it out | Micro tasks | 2 | 0.01 |
| Put a rubber band around a box | Micro tasks | 2 | 0.03 |
| Put eggs into a carton and take them out | Micro tasks | 2 | 0.03 |
| Put folded laundry in a drawer | Micro tasks | 2 | 0.02 |
| Put items into a bag and take them out | Micro tasks | 4 | 0.07 |
| Put items on a scale and take them off | Micro tasks | 1 | 0.01 |
| Put paper into an envelope or folder | Micro tasks | 1 | 0.00 |
| Rearrange Wardrobe | Household | 7 | 0.70 |
| Replace a laptop RAM module | Commercial | 1 | 0.02 |
| Replace a laptop storage drive | Commercial | 1 | 0.05 |
| Replace a toilet seat | Commercial | 1 | 0.10 |
| Replace hot-swap keyboard switches | Commercial | 1 | 0.15 |
| Reset a styling station between clients | Commercial | 1 | 0.15 |
| Restock First-Aid & Medicine | Household | 2 | 0.20 |
| Return a tool to its slot | Micro tasks | 3 | 0.05 |
| Rinse and rack a plate | Micro tasks | 1 | 0.02 |
| Roll a towel | Micro tasks | 2 | 0.03 |
| Screw a lid onto a jar | Micro tasks | 1 | 0.03 |
| Screw and unscrew a cap or lid | Micro tasks | 1 | 0.01 |
| Separate citrus segments | Micro tasks | 2 | 0.03 |
| Set a cup down with the handle facing a chosen side | Micro tasks | 2 | 0.02 |
| Shelve books | Household | 1 | 0.08 |
| Slice a peeled banana and move the pieces to a bowl | Micro tasks | 3 | 0.05 |
| Slice a soft banana with a table knife | Micro tasks | 2 | 0.05 |
| Snap a plastic lid into place | Micro tasks | 1 | 0.01 |
| Sort small objects into containers | Micro tasks | 2 | 0.04 |
| Sort spoons and forks into their sections | Micro tasks | 3 | 0.04 |
| Spread a topping on bread | Micro tasks | 1 | 0.01 |
| Stack and take apart building blocks | Micro tasks | 3 | 0.03 |
| Stick and peel tape or stickers | Micro tasks | 2 | 0.03 |
| Straighten a T-shirt | Micro tasks | 1 | 0.01 |
| Taking Out the Trash | Household | 2 | 0.06 |
| Tape a box shut and open it | Micro tasks | 1 | 0.02 |
| Tidy small items into an organizer | Micro tasks | 1 | 0.02 |
| Tie a cable coil | Micro tasks | 1 | 0.01 |
| Tighten and loosen a nut | Micro tasks | 1 | 0.02 |
| Tighten cabinet & door hardware | Household | 3 | 0.21 |
| Toy Pickup & Organization | Household | 1 | 0.07 |
| Turn a cup upright on a tray | Micro tasks | 1 | 0.01 |
| Turn a sock right side out | Micro tasks | 1 | 0.01 |
| Turn knobs and dials | Micro tasks | 2 | 0.02 |
| Unloading Dishwasher and Putting Dishes Away | Household | 1 | 0.14 |
| Unloading the Laundry Machine | Household | 2 | 0.12 |
| Unpack and display a batch of new garments | Commercial | 1 | 0.14 |
| Untangle a garment and lay it flat | Micro tasks | 2 | 0.03 |
| Untangle a USB cable | Micro tasks | 1 | 0.03 |
| Water a plant | Micro tasks | 1 | 0.01 |
| Water Houseplants | Household | 1 | 0.10 |
| Wipe one area of a table clean | Micro tasks | 4 | 0.06 |
| Zip a filled pouch | Micro tasks | 5 | 0.09 |
| Zip and unzip a bag or jacket | Micro tasks | 2 | 0.03 |

## Capture devices

| Device | Episodes | Hours |
| --- | ---: | ---: |
| Apple iPhone 13 | 29 | 1.44 |
| Apple iPhone 12 | 25 | 1.13 |
| Apple iPhone 15 Pro Max | 14 | 0.94 |
| Apple iPhone 14 | 16 | 0.65 |
| Apple iPhone 11 | 14 | 0.57 |
| Apple iPhone 16 Pro | 4 | 0.45 |
| Apple iPhone 14 Pro | 8 | 0.42 |
| Apple iPhone 12 Pro | 6 | 0.41 |
| Samsung Galaxy S22 | 8 | 0.33 |
| Apple iPhone 17 Pro Max | 7 | 0.33 |
| Apple iPhone 13 Pro | 5 | 0.31 |
| Apple iPhone 12 mini | 5 | 0.28 |
| Apple iPhone 15 | 13 | 0.28 |
| Apple iPhone 14 Pro Max | 7 | 0.23 |
| Samsung Galaxy S24 Ultra | 3 | 0.22 |
| Apple iPhone 16 | 6 | 0.22 |
| Apple iPhone 12 Pro Max | 3 | 0.22 |
| Apple iPhone 11 Pro | 4 | 0.17 |
| Apple iPhone 15 Pro | 4 | 0.15 |
| Apple iPhone 14 Plus | 7 | 0.15 |
| Apple iPhone 17 | 3 | 0.14 |
| Apple iPhone 13 Pro Max | 6 | 0.13 |
| Samsung Galaxy S23 | 3 | 0.11 |
| Samsung Galaxy S21 FE | 2 | 0.11 |
| Samsung Galaxy S21+ | 2 | 0.10 |
| Samsung Galaxy S25 FE | 2 | 0.09 |
| Samsung Galaxy S21 | 1 | 0.09 |
| Samsung Galaxy S23 Ultra | 1 | 0.07 |
| Apple iPhone 16 Pro Max | 7 | 0.05 |
| Apple iPhone 13 mini | 2 | 0.05 |
| Google Pixel 6 | 1 | 0.05 |
| Google Pixel 6 Pro | 1 | 0.04 |
| Apple iPhone18,2 | 4 | 0.04 |
| Apple iPhone18,3 | 4 | 0.04 |
| Apple iPhone 16 Plus | 3 | 0.04 |
| Apple iPhone 11 Pro Max | 2 | 0.04 |
| Apple iPhone 18 Pro Max | 3 | 0.04 |
| Samsung Galaxy S25 Ultra | 2 | 0.02 |
| Google Pixel 9 Pro XL | 1 | 0.02 |
| Apple iPhone 15 Plus | 1 | 0.02 |
| Samsung Galaxy S24 | 1 | 0.01 |
| Samsung Galaxy S23 FE | 1 | 0.01 |
| Apple iPhone 17 Pro | 1 | 0.01 |

## Countries

| Country | Episodes | Hours |
| --- | ---: | ---: |
| BR | 56 | 2.83 |
| ID | 20 | 0.81 |
| PH | 23 | 0.80 |
| CO | 10 | 0.75 |
| UA | 20 | 0.66 |
| KE | 9 | 0.48 |
| US | 7 | 0.42 |
| ZA | 8 | 0.32 |
| PT | 9 | 0.31 |
| NG | 15 | 0.30 |
| PL | 5 | 0.25 |
| SE | 4 | 0.24 |
| unknown | 1 | 0.19 |
| VN | 2 | 0.17 |
| GB | 1 | 0.14 |
| CA | 1 | 0.14 |
| IT | 1 | 0.13 |
| ES | 3 | 0.12 |
| JP | 3 | 0.11 |
| MX | 1 | 0.10 |
| IN | 2 | 0.09 |
| GE | 2 | 0.09 |
| FI | 1 | 0.08 |
| TR | 2 | 0.07 |
| VE | 2 | 0.06 |
| LY | 1 | 0.06 |
| CR | 4 | 0.05 |
| AR | 2 | 0.05 |
| FR | 2 | 0.05 |
| GH | 1 | 0.04 |
| CL | 4 | 0.04 |
| SA | 3 | 0.04 |
| BO | 2 | 0.03 |
| PK | 1 | 0.03 |
| ZM | 1 | 0.03 |
| MY | 1 | 0.03 |
| DO | 2 | 0.02 |
| CY | 2 | 0.02 |
| BD | 1 | 0.02 |
| AM | 2 | 0.02 |
| DE | 2 | 0.01 |
| HK | 1 | 0.01 |
| BW | 1 | 0.01 |
| IE | 1 | 0.01 |

## Per-episode fields

`meta/episodes/*.parquet` carries, per episode: `task_id`, `task_title`, `task_category`, `task_instructions`, `contributor_id` (a salted hash, stable within this export and unlinkable to any account), `country` (ISO 3166-1 alpha-2 of the capture location, empty when unknown), `device_model`, `recorded_month` (`YYYY-MM` of the capture), `setting` (`RESIDENTIAL` or `COMMERCIAL`, the place the task is recorded in; empty when the task states none), `video_width`, `video_height`, `video_fps` (the episode's own rate), `duration_s` and `video_rendition` (which stored copy of the video ships).

## Collection and consent

Every episode was recorded by a contributor on their own device for a published Wake task, under Wake's contributor recording agreement.

Videos carry no audio track and no location metadata. Capture location is reduced to a country and capture time to a month.

## License

This dataset is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

## Acceptable use

You may not use this dataset to identify, track or profile any person, for surveillance, or to infer anyone's identity, location or other personal attributes.

## Frequently asked questions

**What is Wake Egocentric 10h?**
A 10.21-hour free public sample of first-person (egocentric) workplace video with time-aligned IMU data, in LeRobot v3.0 format. It has 242 episodes, 1,102,625 frames, 130 tasks, 196 contributors, 43 countries and 43 capture devices.

**What does egocentric mean here?**
Egocentric means viewed from the perspective of the person doing the work. In this dataset that is a head-mounted phone camera, so both hands can stay free and in view. See [What is egocentric data for robot learning?](https://wake.inc/blog/what-is-egocentric-data/).

**Does this dataset include robot actions?**
No. Egocentric video records a person's view. Robot actions need separately measured signals or a justified mapping. This export is human demonstration video; it does not include a measured robot action stream. See [Robot training data](https://wake.inc/robot-training-data/).

**Does it include hand tracking or hand keypoints?**
Hand tracking, yes. The hand state in `observation.state` and `action` is estimated from the video by a hand-pose model; 1,061,940 of 1,102,625 frames (96.3%) carry hand state, and every one of the 242 episodes has some. Per-joint hand keypoints are not included. Task titles, instructions, categories and the other per-episode fields listed above are included.

**What IMU data is included?**
Linear acceleration with gravity removed (m/s²), angular velocity (rad/s), and a unit orientation quaternion, aligned to the delivered video. 1,079,815 of 1,102,625 frames have IMU samples; frames without samples are stored as zeros and are omitted from the statistics.

**What format is the data in?**
LeRobot v3.0. See `meta/info.json` (`codebase_version` v3.0) and `wake-delivery.json` (`format` `lerobot_v3`).

**How was the data collected?**
Every episode was recorded by a contributor on their own device for a published Wake task, under Wake's contributor recording agreement. Compatible devices are described at [wake.inc/devices](https://wake.inc/devices/).

**Is there audio or precise location?**
No. Videos have no audio track and no location metadata. Capture location is reduced to a country, and capture time to a month.

**What is the license?**
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

**How do I download this sample?**
This is a free public sample, downloadable directly from this page, licensed under Apache License 2.0. Email hello@wake.inc to ask about additional hours or a custom collection. Company contact is listed on [About Wake](https://wake.inc/about/). Wake handles personal information under [wake.inc/privacy](https://wake.inc/privacy/).

**How do I request removal of an episode?**
Email privacy@wake.inc with the episode's `episode_index`.

## Citation

```bibtex
@misc{wake_egocentric_10h_2026,
  title        = {Wake Egocentric 10h},
  author       = {{Wake Inc}},
  year         = {2026},
  howpublished = {Hugging Face dataset},
  url          = {https://huggingface.co/datasets/wake-inc/wake-egocentric-10h-sample},
  note         = {First-person workplace video with time-aligned IMU data in LeRobot v3.0 format. 10.21 hours, 242 episodes.}
}
```

## Access and contact

This is a free public sample, downloadable directly from this page, licensed under Apache License 2.0.

- Additional hours or a custom collection: [hello@wake.inc](mailto:hello@wake.inc)
- Episode takedown: [privacy@wake.inc](mailto:privacy@wake.inc) with the `episode_index`
- Website: [wake.inc](https://wake.inc)
- About: [wake.inc/about](https://wake.inc/about/)
- Privacy: [wake.inc/privacy](https://wake.inc/privacy/)
- LinkedIn: [buildwithwake](https://www.linkedin.com/company/buildwithwake)
- X: [@buildwithwake](https://x.com/buildwithwake)
- GitHub: [wake-inc](https://github.com/wake-inc)

## Community

- Telegram: [Wake Community](https://t.me/wakeinc)
- WhatsApp: [Wake Community](https://chat.whatsapp.com/FQ0LeWrA6Ya7HykTrlPREe)
- WhatsApp Channel: [Wake Contributors](https://whatsapp.com/channel/0029Vb9ZzfG6LwHkmDrNHv08)
