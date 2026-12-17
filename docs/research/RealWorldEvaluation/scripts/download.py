"""Download the sound files for each observation from iNaturalist.

Already downloaded files are skipped to save from dodgy networks.
Throttled as iNat has a tendency to block anyone taking the mick (5GB an hour, 24GB a day).
"""
import os
import sys
import time

import pandas as pd
import requests

# USER_NAME = "YOURNAMEHERE"  # Replace with your username
USER_AGENT = f"Project Echo evaluation ({USER_NAME})"  
API_URL = "https://api.inaturalist.org/v1/observations"
BATCH_SIZE = 200
GB = 1000 ** 3
MAX_BYTES_PER_HOUR = 4 * GB
MAX_BYTES_PER_RUN = 20 * GB

headers = {"User-Agent": USER_AGENT}
observations = pd.read_csv("data/observations.csv", dtype=str)
obs_ids = list(observations["obs_id"])
os.makedirs("data/sounds", exist_ok=True)

rows = []
found = 0
already_had = 0
downloaded = 0
failed = 0
run_bytes = 0
hour_bytes = 0
hour_start = time.time()

for start in range(0, len(obs_ids), BATCH_SIZE):
    batch = obs_ids[start:start + BATCH_SIZE]
    response = requests.get(API_URL, headers=headers, timeout=60,
                            params={"id": ",".join(batch), "per_page": BATCH_SIZE})
    response.raise_for_status()
    time.sleep(1)

    for obs in response.json()["results"]:
        found += 1
        for sound in obs["sounds"]:
            url = sound.get("file_url")
            if not url:
                continue

            # The file extension comes from the URL
            extension = url.split("?")[0].rsplit(".", 1)[-1]
            file_name = f"{obs['id']}_{sound['id']}.{extension}"
            path = os.path.join("data/sounds", file_name)

            if os.path.exists(path):
                already_had += 1
            else:
                try:
                    audio = requests.get(url, headers=headers, timeout=120)
                    audio.raise_for_status()
                except requests.RequestException as error:
                    print(f"Failed: {file_name} ({error})")
                    failed += 1
                    continue
                with open(path, "wb") as f:
                    f.write(audio.content)
                downloaded += 1
                run_bytes += len(audio.content)
                hour_bytes += len(audio.content)
                time.sleep(1)

            rows.append({"file": file_name, "obs_id": str(obs["id"]), "sound_id": str(sound["id"]), "licence": sound.get("license_code")})

            if time.time() - hour_start > 3600:
                hour_start = time.time()
                hour_bytes = 0
            if hour_bytes > MAX_BYTES_PER_HOUR:
                wait = 3600 - (time.time() - hour_start)
                print(f"Downloaded 4 GB this hour. Waiting {wait / 60:.0f} minutes.")
                time.sleep(max(wait, 0))
                hour_start = time.time()
                hour_bytes = 0
            if run_bytes > MAX_BYTES_PER_RUN:
                print("Downloaded 20 GB in this run. Wait 24 hours, then run the script again to continue.")
                sys.exit()

    done = min(start + BATCH_SIZE, len(obs_ids))
    print(f"Observations {done} of {len(obs_ids)}: {downloaded} downloaded, "
          f"{already_had} already present, {failed} failed")

pd.DataFrame(rows).to_csv("data/sounds.csv", index=False)
counts = [{"item": "Observations asked for", "count": len(obs_ids)},
          {"item": "Observations found on iNaturalist", "count": found},
          {"item": "Sound files listed", "count": len(rows) + failed},
          {"item": "Already present", "count": already_had},
          {"item": "Downloaded in this run", "count": downloaded},
          {"item": "Failed", "count": failed},
          {"item": "MB downloaded in this run", "count": run_bytes // 1000 ** 2}]
pd.DataFrame(counts).to_csv("results/download_counts.csv", index=False)

print("Saved data/sounds.csv and results/download_counts.csv")
if failed > 0:
    print(f"Files that failed: {failed}. Run the script again to retry them.")
