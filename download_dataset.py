
import kagglehub
import shutil
import os

# Download dataset
path = kagglehub.dataset_download(
    "shivamb/real-or-fake-fake-jobposting-prediction"
)

print("Dataset location:", path)

# Create dataset folder
os.makedirs("dataset", exist_ok=True)

# Find and copy CSV
for file in os.listdir(path):
    if file.endswith(".csv"):
        source = os.path.join(path, file)
        destination = os.path.join(
            "dataset", "fake_job_postings.csv"
        )

        shutil.copy2(source, destination)

        print("CSV file copied successfully!")
        print("Saved at:", destination)
        break
else:
    print("CSV file not found!")