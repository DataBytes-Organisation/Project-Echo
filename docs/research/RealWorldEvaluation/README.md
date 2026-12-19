# Project Echo model evaluation

Tests the Project Echo EfficientNetV2 model (repo commit `f080ee3`) on iNaturalist sound
recordings from Victoria, using the GBIF export in `data/`. Each step saves CSV files to `results/`.

## Requirements

Debian with git, curl and ffmpeg:

```bash
sudo apt install git curl ffmpeg
```

## Steps

Run every command from this folder.

1. Set up uv, Python 3.10, the engine and a virtual environment, all inside this folder.
   Run `source` again in each new terminal.

   ```bash
   bash setup.sh
   source .venv/bin/activate
   ```

2. Check the model runs.

   ```bash
   python scripts/check_model.py
   ```

3. Keep observations from Victoria that are identified to species.

   ```bash
   python scripts/filter.py
   ```

4. Download the sounds. Set `USER_AGENT` in `scripts/download.py` first.
   To stay within iNaturalist's limits it stops after 20 GB. Run it again after 24 hours to continue.

   ```bash
   python scripts/download.py
   ```

5. Build the dataset: species with 10 or more observations, split 70/15/15 by observation,
   and the loudest 5 seconds of each recording as mono 32 kHz.

   ```bash
   python scripts/build.py
   ```

6. Run every clip of the species the model knows through the model.

   ```bash
   python scripts/evaluate.py
   ```

7. Summarise the results. The headline accuracy is in `results/summary.csv`.

   ```bash
   python scripts/summarise.py
   ```

## Notes

- Model labels are matched to species by exact name. Labels that use other names
  (`spodov`, `Cervus Unicolour`, `Cincloramphus mathewsi`) are not scored.
- Data: GBIF occurrence download `0027786-261118162104854`.