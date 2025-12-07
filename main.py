from src import data_loader, preprocessing, train
import sys
import os

def main():
    print("---------------------------------------")
    print("Running CKD Prediction Pipeline")
    print("---------------------------------------")
    
    # Step 1: Data Acquisition
    print("\n[Step 1] Data Acquisition")
    data_path = data_loader.download_data()
    if not data_path and not os.path.exists(os.path.join('data', 'raw')):
        print("Failed to download data and no local data found. Exiting.")
        sys.exit(1)
        
    # Step 2: Preprocessing
    print("\n[Step 2] Data Preprocessing")
    preprocessing.preprocess_data()
    
    # Step 3: Model Training
    print("\n[Step 3] Model Training")
    train.train_models()
    
    print("\n---------------------------------------")
    print("Pipeline Execution Completed Successfully.")
    print("Run 'streamlit run app.py' to launch the application.")
    print("---------------------------------------")

if __name__ == "__main__":
    main()
