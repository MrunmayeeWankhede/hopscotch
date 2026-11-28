"""Step 1: download the three Steinmetz .npz files (~250 MB total) into data/raw/."""
import argparse

from hopscotch.steinmetz import download

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    download(ap.parse_args().raw_dir)
