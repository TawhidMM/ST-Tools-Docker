import os
import sys
import random
import shutil
import warnings
from pathlib import Path

import yaml

sys.path.insert(0, "/opt/STAIG")

import sys
import os
import yaml
import random
import warnings

warnings.filterwarnings("ignore")

import torch
import numpy as np
import scanpy as sc
import pandas as pd

from staig.adata_processing import LoadSingle10xAdata
from staig.staig import STAIG
from extract_image_features import extract_image_features


# -----------------------------
# Paths
# -----------------------------
INPUT_PATH = Path("/input")            # read-only
WORKSPACE = Path("/workspace")
OUTPUT_PATH = WORKSPACE / "outputs"
DATASET_PATH = WORKSPACE / "dataset"   # writable mirror of /input
IMG_EMBEDDINGS_PATH = DATASET_PATH / "embeddings.npy"


def mirror_dataset(src: Path, dst: Path) -> None:
    """Recreate src as real directories with symlinked files (no data copied)."""
    if dst.exists():
        shutil.rmtree(dst)
    for root, dirs, files in os.walk(src):
        target_dir = dst / Path(root).relative_to(src)
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in files:
            (target_dir / name).symlink_to(Path(root) / name)


mirror_dataset(INPUT_PATH, DATASET_PATH)



# -----------------------------
# Load config (YAML only)
# -----------------------------
config_file = Path('/workspace/config/config.yml')

with open(config_file) as f:
    config = yaml.safe_load(f)



# -----------------------------
# Determinism
# -----------------------------
seed = int(config.get("seed", 42))

torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.use_deterministic_algorithms(True)



class Args:
    label = False
args = Args()    
# -----------------------------
# Load data (Space Ranger dir)
# -----------------------------
use_image_emb = config["use_morphology"] == "Yes"

if use_image_emb and not IMG_EMBEDDINGS_PATH.exists():
    extract_image_features(
        DATASET_PATH,
        OUTPUT_PATH,
        WORKSPACE,
        DATASET_PATH,
    )


single_view = not use_image_emb

adata = LoadSingle10xAdata(
    path=DATASET_PATH,
    n_neighbors=config["num_neigh"],
    n_top_genes=config["num_gene"],
    image_emb=use_image_emb,
    label=args.label,
).run()


# -----------------------------
# Train + evaluate
# -----------------------------
staig = STAIG(
    args=args,
    config=config,
    single=single_view
)

staig.adata = adata
staig.train()
staig.eva()
staig.cluster(label=args.label)



df = pd.DataFrame({
    "barcode": adata.obs_names,
    "domain": adata.obs["domain"].astype(int)
})
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH / "predictions.csv", index=False)

embeddings = adata.obsm['emb']

embed_df = pd.DataFrame(
    embeddings,
    index=adata.obs_names,
    columns=[f"Staig_dim_{i+1}" for i in range(embeddings.shape[1])]
)

embed_df.to_csv(OUTPUT_PATH / "embeddings.csv", index=True)