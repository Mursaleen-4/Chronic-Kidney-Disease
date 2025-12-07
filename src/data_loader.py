import kagglehub
import shutil
import os

def download_data():
    """
    Downloads the Chronic Kidney Disease dataset from Kaggle.
    Uses 'mansoordaku/ckdisease' dataset.
    """
    print("Downloading dataset...")
    
    # Download latest version
    path = kagglehub.dataset_download("mansoordaku/ckdisease")
    
    print("Path to dataset files:", path)
    
    # Move files to data/raw
    target_dir = os.path.join(os.getcwd(), 'data', 'raw')
    os.makedirs(target_dir, exist_ok=True)
    
    # kagglehub downloads to a cache directory. We need to find the CSV file and move it.
    for file in os.listdir(path):
        if file.endswith(".csv"):
            src_file = os.path.join(path, file)
            dst_file = os.path.join(target_dir, file)
            print(f"Moving {src_file} to {dst_file}")
            shutil.copy(src_file, dst_file)
            print("Download completed successfully.")
            return dst_file
    
    print("No CSV file found in the downloaded dataset.")
    return None

if __name__ == "__main__":
    download_data()
