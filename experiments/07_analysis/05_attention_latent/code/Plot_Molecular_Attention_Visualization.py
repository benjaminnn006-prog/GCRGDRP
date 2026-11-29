import os
import sys
from pathlib import Path
from io import BytesIO
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from PIL import Image

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch
from torch_geometric.utils import to_dense_batch

PROJECT_ROOT = next(
    path for path in Path(__file__).resolve().parents
    if (path / "PROJECT_ROOT").exists()
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.project_paths import (
    GDSC_DATA_DIR,
    MAIN_GCMG_RESULTS_DIR,
    experiment_results_dir,
    resolve_latest_run,
)

from Model_DAE import Encoder
from Model_GNN import GNN
from Model_RegGAN import Generator


sys.stdout.reconfigure(encoding="utf-8")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = str(GDSC_DATA_DIR)
SMILES_PATH = str(GDSC_DATA_DIR / "SMILES_dict.pkl")
MODEL_RUN_DIR = resolve_latest_run(
    MAIN_GCMG_RESULTS_DIR,
    'Best_RegGAN_Fold*.pkl',
    env_var='GCMG_REGGAN_DIR',
)
MODEL_PATH = str(MODEL_RUN_DIR / "Best_RegGAN_Fold0.pkl")
TEST_CSV_PATH = os.path.join(DATASET_DIR, "lenient_split_test.csv")
OUT_DIR = str(experiment_results_dir(__file__) / "Molecular_Attention_Visualization")

TARGET_DRUGS = [
    "Sunitinib",
    "Belinostat",
    "QL-X-138",
    "S-Trityl-L-cysteine",
]


def prepare_coexp_features(rma_dict, coexp_dict, top_k=256):
    cells = list(rma_dict.keys())
    gef = torch.tensor([rma_dict[c] for c in cells], dtype=torch.float32)
    _, indices = torch.sort(gef, descending=True)

    coexp_features = {}
    for i, cell in enumerate(cells):
        count = 0
        feature = torch.zeros(512, dtype=torch.float32)
        for j in range(min(top_k, indices.shape[1])):
            idx = int(indices[i, j])
            if idx in coexp_dict:
                count += 1
                feature += torch.tensor(coexp_dict[idx], dtype=torch.float32)
        coexp_features[cell] = (feature / count).tolist() if count > 0 else feature.tolist()
    return coexp_features


class AttentionDataset(Dataset):
    def __init__(self, df, graph_dict, molgnet_dict, rma_dict, coexp_feature_dict):
        self.graphs = []
        for _, row in df.iterrows():
            cell = str(row.iloc[0])
            drug = str(row.iloc[1])
            ic50 = float(row.iloc[-1])
            if drug not in graph_dict or drug not in molgnet_dict or cell not in rma_dict:
                continue

            graph = graph_dict[drug]
            self.graphs.append(
                {
                    "drug": drug,
                    "cell": cell,
                    "data": Data(
                        x=molgnet_dict[drug],
                        edge_index=graph.edge_index,
                        edge_attr=graph.edge_attr,
                        GEF=torch.tensor(rma_dict[cell], dtype=torch.float32),
                        CoExp_Ft=torch.tensor(coexp_feature_dict[cell], dtype=torch.float32),
                        ic50=torch.tensor([ic50], dtype=torch.float32),
                    ),
                }
            )

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]


class CollateFn:
    def __call__(self, batch):
        pyg_list = [
            Data(
                x=item["data"].x,
                edge_index=item["data"].edge_index,
                edge_attr=item["data"].edge_attr,
                ic50=item["data"].ic50,
            )
            for item in batch
        ]
        pyg_batch = Batch.from_data_list(pyg_list)
        gene = torch.stack([item["data"].GEF for item in batch])
        coexp = torch.stack([item["data"].CoExp_Ft for item in batch])
        drugs = [item["drug"] for item in batch]
        cells = [item["cell"] for item in batch]
        return pyg_batch, gene, coexp, drugs, cells


def load_model(gene_dim, device):
    encoder = Encoder(gene_dim).to(device)
    gnn = GNN(in_ch=768, out_ch=768).to(device)
    generator = Generator(None, None, 3, [256, 128, 1, 1, 1, 1], 0.3).to(device)

    checkpoint = joblib.load(MODEL_PATH)
    if isinstance(checkpoint, tuple):
        generator.load_state_dict(checkpoint[1].state_dict())
        encoder.load_state_dict(checkpoint[2].state_dict())
        if len(checkpoint) > 3:
            gnn.load_state_dict(checkpoint[3].state_dict())
    else:
        generator.load_state_dict(checkpoint.state_dict())

    encoder.eval()
    gnn.eval()
    generator.eval()
    return encoder, gnn, generator


def extract_attention(pyg_batch, gene_ft, coexp_ft, encoder, gnn, generator, device):
    pyg_batch = pyg_batch.to(device)
    gene_ft = gene_ft.to(device)
    coexp_ft = coexp_ft.to(device)

    gene_enc = encoder(gene_ft)
    drug_ft = gnn(pyg_batch.x, pyg_batch.edge_index, pyg_batch.batch)

    att_layer = generator.attention_layer
    dense_drug, mask = to_dense_batch(drug_ft, pyg_batch.batch)

    query_gene = F.relu(att_layer.fc_layer_gene(gene_enc)).unsqueeze(1)
    query_coexp = F.relu(att_layer.fc_layer_coexp(coexp_ft)).unsqueeze(1)
    att_mask = mask.unsqueeze(1).unsqueeze(1)

    _, att_gene = att_layer.attention_0(query_gene, dense_drug, dense_drug, att_mask)
    _, att_coexp = att_layer.attention_1(query_coexp, dense_drug, dense_drug, att_mask)

    # One head and one query token are used in this model.
    att_gene = att_gene[:, 0, 0, :]
    att_coexp = att_coexp[:, 0, 0, :]
    att_combined = 0.5 * (att_gene + att_coexp)
    return att_combined.detach().cpu().numpy(), mask.detach().cpu().numpy()


def crop_to_content(image, margin=16):
    arr = np.asarray(image)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]
    mask = ((rgb < 245).any(axis=2)) & (alpha > 0)
    if not mask.any():
        return image
    ys, xs = np.where(mask)
    left = max(xs.min() - margin, 0)
    right = min(xs.max() + margin, image.width - 1)
    top = max(ys.min() - margin, 0)
    bottom = min(ys.max() + margin, image.height - 1)
    return image.crop((left, top, right + 1, bottom + 1))


def draw_molecule_attention(smiles, weights, cmap):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    rdDepictor.Compute2DCoords(mol)

    atom_count = mol.GetNumAtoms()
    if atom_count != len(weights):
        raise ValueError(f"Atom-count mismatch: RDKit={atom_count}, weights={len(weights)}")

    w = np.asarray(weights, dtype=float)
    w_norm = (w - w.min()) / (w.max() - w.min() + 1e-12)

    atom_colors = {}
    atom_radii = {}
    for idx, val in enumerate(w_norm):
        rgba = cmap(float(val))
        atom_colors[idx] = (float(rgba[0]), float(rgba[1]), float(rgba[2]))
        atom_radii[idx] = 0.20 + 0.35 * float(val)

    drawer = rdMolDraw2D.MolDraw2DCairo(1100, 820)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.padding = 0.24
    opts.bondLineWidth = 2.0
    drawer.DrawMolecule(
        mol,
        legend="",
        highlightAtoms=list(range(atom_count)),
        highlightAtomColors=atom_colors,
        highlightAtomRadii=atom_radii,
    )
    drawer.FinishDrawing()
    return crop_to_content(Image.open(BytesIO(drawer.GetDrawingText())).convert("RGBA"))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Using device: {device}")

    print("[*] Loading dictionaries...")
    graph_dict = joblib.load(os.path.join(DATASET_DIR, "GRAPH_dict.pkl"))
    molgnet_dict = joblib.load(os.path.join(DATASET_DIR, "MolGNet_dict.pkl"))
    rma_dict = joblib.load(os.path.join(DATASET_DIR, "RMA_dict.pkl"))
    coexp_dict = joblib.load(os.path.join(DATASET_DIR, "GeneCoExp_dict.pkl"))
    smiles_dict = joblib.load(SMILES_PATH)

    gene_dim = len(next(iter(rma_dict.values())))
    coexp_feature_dict = prepare_coexp_features(rma_dict, coexp_dict)

    print("[*] Loading trained RegGAN model...")
    encoder, gnn, generator = load_model(gene_dim, device)

    df_test = pd.read_csv(TEST_CSV_PATH, header=0)
    df_test = df_test[df_test.iloc[:, 1].astype(str).isin(TARGET_DRUGS)].copy()
    dataset = AttentionDataset(df_test, graph_dict, molgnet_dict, rma_dict, coexp_feature_dict)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=CollateFn())

    attention_by_drug = defaultdict(list)
    pair_count_by_drug = defaultdict(int)

    print("[*] Extracting attention weights from held-out test pairs...")
    with torch.no_grad():
        for pyg_batch, gene_ft, coexp_ft, drugs, _ in loader:
            att, mask = extract_attention(pyg_batch, gene_ft, coexp_ft, encoder, gnn, generator, device)
            for i, drug in enumerate(drugs):
                valid_len = int(mask[i].sum())
                attention_by_drug[drug].append(att[i, :valid_len])
                pair_count_by_drug[drug] += 1

    rows = []
    mean_attention = {}
    for drug in TARGET_DRUGS:
        arrs = attention_by_drug.get(drug, [])
        if not arrs:
            print(f"[!] No held-out pairs found for {drug}")
            continue
        stacked = np.vstack(arrs)
        mean_w = stacked.mean(axis=0)
        mean_attention[drug] = mean_w
        norm_w = (mean_w - mean_w.min()) / (mean_w.max() - mean_w.min() + 1e-12)
        for atom_idx, (raw, norm) in enumerate(zip(mean_w, norm_w)):
            rows.append(
                {
                    "Drug": drug,
                    "AtomIndex": atom_idx,
                    "MeanAttention": raw,
                    "RelativeAttention": norm,
                    "HeldOutPairs": pair_count_by_drug[drug],
                }
            )

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "AtomLevel_Attention_TopCompounds.csv"), index=False)

    print("[*] Drawing molecular attention maps...")
    cmap = plt.get_cmap("YlOrRd")
    panels = []
    for drug in TARGET_DRUGS:
        title = f"{drug} (n={pair_count_by_drug[drug]})"
        panels.append((title, draw_molecule_attention(smiles_dict[drug], mean_attention[drug], cmap)))

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.2))
    panel_labels = ["A", "B", "C", "D"]
    for ax, (panel_label, (title, image)) in zip(axes.flat, zip(panel_labels, panels)):
        ax.imshow(image)
        ax.axis("off")
        ax.set_title(title, fontsize=11.8, fontweight="bold", pad=5)
        ax.text(
            0.02,
            0.96,
            panel_label,
            transform=ax.transAxes,
            fontsize=13,
            fontweight="bold",
            va="top",
            ha="left",
        )

    sm = cm.ScalarMappable(norm=colors.Normalize(vmin=0, vmax=1), cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cbar.set_label("Relative atom-level attention", fontsize=11, fontweight="bold")
    cbar.ax.tick_params(labelsize=9)

    plt.subplots_adjust(left=0.03, right=0.90, top=0.95, bottom=0.04, wspace=0.08, hspace=0.18)

    for ext in ["pdf", "png", "svg"]:
        out_path = os.path.join(OUT_DIR, f"Figure_Molecular_Attention_Visualization.{ext}")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"    saved: {out_path}")

    plt.close(fig)
    print("[*] Done.")


if __name__ == "__main__":
    main()
