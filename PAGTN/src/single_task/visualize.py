import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

# ------------------------
# RDKit for molecule viz
# ------------------------
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem import rdmolfiles, rdmolops, AllChem
from rdkit.Chem.Draw import rdMolDraw2D

# ------------------------
# Lightning & DGL
# ------------------------
import pytorch_lightning as pl
from pytorch_lightning import seed_everything

import dgl
from dgllife.utils import smiles_to_complete_graph, PAGTNAtomFeaturizer, PAGTNEdgeFeaturizer

# ------------------------
# Captum for Integrated Gradients
# ------------------------

from captum.attr import IntegratedGradients

# ------------------------
# Import your code
# ------------------------
from datamodule import PagtnDataModuleSingleTask, PagtnDataModuleSingleTaskWithGroup
from model import PAGTNLightning

########################################
# 1. Load Model & Data
########################################

def load_trained_model(
    best_model_path: str,
    device: str = "cpu",
):
    """
    Loads your trained single-task PAGTNLightning model from a .ckpt file.
    """
    model = PAGTNLightning.load_from_checkpoint(best_model_path, map_location=device)
    model.eval()
    model.to(device)
    return model

def load_data_module(
    csv_path: str,
    batch_size: int,
    use_featurized: bool,
    featurized_dir: str,
):
    """
    Loads the PagtnDataModule used in training so we can
    process the dataset in the same way.
    """
    data_module = PagtnDataModuleSingleTask(
        csv_path=csv_path,
        batch_size=batch_size,
        split_ratio=0.1,         # Adjust as per your original training split
        stratify=True,
        random_state=72,
        num_workers=8,          # For demonstration; adjust as needed
        featurizer_kwargs={"max_length": 5},  
        use_featurized=use_featurized,
        featurized_dir=featurized_dir,
    )
    data_module.setup()
    return data_module

def load_data_module_with_group(
    csv_path: str,
    batch_size: int,
    use_featurized: bool,
    featurized_dir: str,
):
    """
    Loads the PagtnDataModuleSingleTaskWithGroup used in training so that
    the dataset returns (graph, RI, group) tuples.
    """
    data_module = PagtnDataModuleSingleTaskWithGroup(
        csv_path=csv_path,
        batch_size=batch_size,
        split_ratio=0.1,         # Adjust as per your original training split
        stratify=True,
        random_state=72,
        num_workers=8,           # For demonstration; adjust as needed
        featurizer_kwargs={"max_length": 5},
        use_featurized=use_featurized,
        featurized_dir=featurized_dir,
    )
    data_module.setup()
    return data_module
########################################
# 2. Embedding Space Visualization
########################################

def extract_graph_embeddings(model, dataloader, device="cpu"):
    """
    Passes each batch through the model and extracts the *graph-level*
    embeddings. We can do this by:
      1) Getting node embeddings from the final layer.
      2) Pooling them (mean, sum, etc.) to get a single vector per graph.

    Here, we'll do a simple *mean* pooling over node embeddings.

    Returns:
        - all_embeds: (N, D) array of graph embeddings
        - all_labels: (N,) array of the label (RI)
    """
    model.eval()
    all_embeds = []
    all_labels = []

    # We assume the final embedding is in model.pagtn(...).
    # By default, model(...) returns a shape (B,1) for predictions,
    # so we need to grab node embeddings from the internal GNN forward pass.
    # We'll add a small hook or internal method for that.
    
    for batch_graphs, batch_labels in dataloader:
        batch_graphs = batch_graphs.to(device)
        batch_labels = batch_labels.to(device)

        # -- We do a forward pass but intercept the node embeddings:
        node_feats = batch_graphs.ndata['x']
        edge_feats = batch_graphs.edata['edge_attr']
        
        # The underlying model is model.pagtn, which returns graph-level predictions.
        # To get node embeddings, we can do something like a partial forward:
        with torch.no_grad():
            # If you have not modified your PAGTNLightning or PAGTNPredictor to return
            # node embeddings, you'll need to hack around or modify them temporarily:
            # We'll do a quick modification by calling model.pagtn.model(...) ourselves.
            
            atom_h = model.pagtn.model(batch_graphs, node_feats, edge_feats)
            
            # The final step in PAGTNPredictor is:
            #   cat([node_feats, atom_h], dim=1) -> MLPNodeReadout -> pooling
            # We'll replicate the "atom_output" step manually:
            atom_concat = torch.cat([node_feats, atom_h], dim=1)
            
            # Option 1: This is the per-node feature before readout.
            # We can average across nodes in each graph to get a single embedding:
            # Use DGL to scatter-mean over each graph
            with batch_graphs.local_scope():
                batch_graphs.ndata['node_emb'] = atom_concat
                # Simple mean pooling
                graph_emb = dgl.sum_nodes(batch_graphs, 'node_emb')
            
            # Now graph_emb is shape (B, node_out_feats).
            # That is our "embedding" for each graph in the batch.
        
        all_embeds.append(graph_emb.cpu().numpy())
        all_labels.append(batch_labels.cpu().numpy())
    
    all_embeds = np.concatenate(all_embeds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    return all_embeds, all_labels

def extract_graph_embeddings_with_groups(model, dataloader, device="cpu"):
    """
    Passes each batch through the model and extracts the *graph-level*
    embeddings along with the group information.
    
    Returns:
        - all_embeds: (N, D) array of graph embeddings.
        - all_labels: (N,) array of the label (RI).
        - all_groups: list of group identifiers for each graph.
    """
    model.eval()
    all_embeds = []
    all_labels = []
    all_groups = []
    
    for batch in dataloader:
        # Expecting each batch to be a tuple: (batched_graph, labels, groups)
        batch_graphs, batch_labels, batch_groups = batch
        batch_graphs = batch_graphs.to(device)
        batch_labels = batch_labels.to(device)
        
        # Retrieve node and edge features
        node_feats = batch_graphs.ndata['x']
        edge_feats = batch_graphs.edata['edge_attr']
        
        with torch.no_grad():
            # Forward pass to get node embeddings from the internal GNN.
            atom_h = model.pagtn.model(batch_graphs, node_feats, edge_feats)
            # Concatenate the original node features with the new features.
            atom_concat = torch.cat([node_feats, atom_h], dim=1)
            with batch_graphs.local_scope():
                batch_graphs.ndata['node_emb'] = atom_concat
                # Here we use sum pooling (you can swap for mean or another strategy)
                graph_emb = dgl.sum_nodes(batch_graphs, 'node_emb')
        
        all_embeds.append(graph_emb.cpu().numpy())
        all_labels.append(batch_labels.cpu().numpy())
        all_groups.extend(batch_groups)  # Assumes batch_groups is a list
        
    all_embeds = np.concatenate(all_embeds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    return all_embeds, all_labels, all_groups

def plot_embeddings(embeddings, labels, method="pca", filename="embedding_plot.png"):
    """
    Plots the 2D projection of the embeddings using PCA, t-SNE, or UMAP,
    and saves the plot as an image file.
    """
    method = method.lower()
    if method == "pca":
        reducer = PCA(n_components=2)
    elif method == "tsne":
        reducer = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
    elif method == "umap":
        try:
            import umap
        except ImportError:
            print("UMAP not installed. Please install umap-learn to use UMAP.")
            return
        reducer = umap.UMAP(n_components=2, random_state=42)
    else:
        raise ValueError("Invalid method. Choose 'pca', 'tsne', or 'umap'.")
    
    reduced = reducer.fit_transform(embeddings)
    
    plt.figure(figsize=(8,6))
    sc = plt.scatter(reduced[:, 0], reduced[:, 1], c=labels, cmap="viridis", alpha=0.7)
    plt.colorbar(sc, label="Retention Index (RI)")
    plt.title(f"2D {method.upper()} of PAGTN Embeddings")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()
 
def plot_embeddings_3d(embeddings, labels, method="pca", filename="embedding_plot_3d.png"):
    """
    3D visualization of embeddings using PCA, t-SNE, or UMAP.
    The plot is saved to a file (no plt.show() for HPC/Slurm).
    """
    method = method.lower()
    if method == "pca":
        reducer = PCA(n_components=3)
    elif method == "tsne":
        reducer = TSNE(n_components=3, perplexity=30, n_iter=1000, random_state=42)
    elif method == "umap":
        try:
            import umap
        except ImportError:
            print("UMAP not installed. Please install umap-learn to use this method.")
            return
        reducer = umap.UMAP(n_components=3, random_state=42)
    else:
        raise ValueError("Invalid method. Choose 'pca', 'tsne', or 'umap'.")
    
    reduced = reducer.fit_transform(embeddings)
    
    fig = plt.figure(figsize=(10,8))
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter(reduced[:,0], reduced[:,1], reduced[:,2], c=labels, cmap="viridis", alpha=0.7)
    fig.colorbar(sc, ax=ax, label="Retention Index (RI)")
    ax.set_title(f"3D {method.upper()} of PAGTN Embeddings")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.set_zlabel("Component 3")
    
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_embeddings_by_group(embeddings, groups, method="pca", filename="embedding_plot_by_group.png", save_reduced=False):
    """
    Plots the 2D projection of the embeddings using PCA, t-SNE, or UMAP,
    coloring each point by its group. A legend is added to indicate the groups.
    """
    method = method.lower()
    if method == "pca":
        reducer = PCA(n_components=2)
    elif method == "tsne":
        reducer = TSNE(n_components=2, perplexity=50, n_iter=1000, random_state=42)
    elif method == "umap":
        try:
            import umap
        except ImportError:
            print("UMAP not installed. Please install umap-learn to use UMAP.")
            return
        reducer = umap.UMAP(n_components=2, random_state=42)
    else:
        raise ValueError("Invalid method. Choose 'pca', 'tsne', or 'umap'.")
    
    reduced = reducer.fit_transform(embeddings)
    
    plt.figure(figsize=(8,6))
    unique_groups = sorted(set(groups))
    # Use a colormap with enough distinct colors.
    cmap = plt.cm.get_cmap("gist_ncar", len(unique_groups))
    for i, group in enumerate(unique_groups):
        idx = [j for j, g in enumerate(groups) if g == group]
        plt.scatter(reduced[idx, 0], reduced[idx, 1], color=cmap(i), label=str(group), alpha=0.7)
    plt.legend(title="Group", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.title(f"2D {method.upper()} of PAGTN Embeddings Colored by Group")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()
    
    # Save reduced data and groups for interactive viewing later.
    if save_reduced:
        data_filename = os.path.splitext(filename)[0] + "_data.npz"
        np.savez(data_filename, reduced=reduced, groups=groups)
    
def plot_embeddings_3d_by_group(embeddings, groups, method="pca", filename="embedding_plot_3d_by_group.png", save_reduced=False):
    """
    3D visualization of embeddings using PCA, t-SNE, or UMAP,
    coloring points by group and adding a legend.
    """
    method = method.lower()
    if method == "pca":
        reducer = PCA(n_components=3)
    elif method == "tsne":
        reducer = TSNE(n_components=3, perplexity=50, n_iter=1000, random_state=42)
    elif method == "umap":
        try:
            import umap
        except ImportError:
            print("UMAP not installed. Please install umap-learn to use this method.")
            return
        reducer = umap.UMAP(n_components=3, random_state=42)
    else:
        raise ValueError("Invalid method. Choose 'pca', 'tsne', or 'umap'.")
    
    reduced = reducer.fit_transform(embeddings)
    
    fig = plt.figure(figsize=(10,8))
    ax = fig.add_subplot(111, projection='3d')
    unique_groups = sorted(set(groups))
    cmap = plt.cm.get_cmap("gist_ncar", len(unique_groups))
    for i, group in enumerate(unique_groups):
        idx = [j for j, g in enumerate(groups) if g == group]
        ax.scatter(reduced[idx, 0], reduced[idx, 1], reduced[idx, 2],
                   color=cmap(i), label=str(group), alpha=0.7)
    ax.legend(title="Group", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.set_title(f"3D {method.upper()} of PAGTN Embeddings Colored by Group")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.set_zlabel("Component 3")
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    
    if save_reduced:
        # Save reduced data and groups for interactive viewing later.
        data_filename = os.path.splitext(filename)[0] + "_data.npz"
        np.savez(data_filename, reduced=reduced, groups=groups)
 
########################################
# 3. Attention Extraction & Visualization
########################################

# (A) We first create a custom subclass that retains attention scores
#     from each PAGTNLayer. The original DGL code does not return them.
#     We'll show a minimal example.
from dgl.nn.functional import edge_softmax
import torch.nn as nn
import dgl.function as fn
from dgllife.model.gnn.pagtn import PAGTNLayer as OriginalPAGTNLayer

class PAGTNLayerWithAttn(OriginalPAGTNLayer):
    """Subclass the original PAGTNLayer to store attention scores in forward()."""
    
    def __init__(self, node_in_feats, node_out_feats, edge_feats, dropout=0.1, activation=nn.LeakyReLU(0.2)):
        super().__init__(node_in_feats, node_out_feats, edge_feats, dropout, activation)
        
        # A place to store the last forward's attention
        self.layer_attention = None
        
        
    def forward(self, g, node_feats, edge_feats):
        """Same code as parent, but we store `atn_scores` in g.edata['a'] for retrieval."""
        g = g.local_var()
        g.ndata['src'] = self.dropout(self.attn_src(node_feats))
        g.ndata['dst'] = self.dropout(self.attn_dst(node_feats))
        edg_atn = self.dropout(self.attn_edg(edge_feats)).unsqueeze(-2)
        g.apply_edges(fn.u_add_v('src', 'dst', 'e'))
        atn_scores_raw = self.act(g.edata.pop('e') + edg_atn)
        
        atn_scores = self.attn_dot(atn_scores_raw)
        atn_scores = edge_softmax(g, atn_scores)
        atn_scores = self.dropout(atn_scores)
        
        self.layer_attention = atn_scores.detach().cpu()  # store normalized attention for visualization
        
        # Next, normal message passing:
        g.ndata['src'] = self.msg_src(node_feats)
        g.ndata['dst'] = self.msg_dst(node_feats)
        g.apply_edges(fn.u_add_v('src', 'dst', 'e'))
        atn_inp = g.edata.pop('e') + self.msg_edg(edge_feats).unsqueeze(-2)
        atn_inp = self.act(atn_inp)
        g.edata['msg'] = atn_scores * atn_inp
        g.update_all(fn.copy_e('msg', 'm'), fn.sum('m', 'feat'))
        out = g.ndata.pop('feat') + self.wgt_n(node_feats)
        return self.act(out)

# Then we can similarly create a GNN class that uses PAGTNLayerWithAttn
# or patch your existing model. For simplicity, we'll define a function
# that manually swaps in the new layers so we can retrieve attention.

def inject_attn_layers(model):
    """
    Replaces the `PAGTNLayer` objects in model.pagtn.model with `PAGTNLayerWithAttn`
    so that we can access attention scores in `g.edata['a']`.
    Returns the modified model in place.
    """
    # model.pagtn.model.model is nn.ModuleList of PAGTNLayer
    for i, layer in enumerate(model.pagtn.model.model): 
        # layer is a PAGTNLayer
        new_layer = PAGTNLayerWithAttn(
            layer.attn_src.in_features,
            layer.msg_src.out_features,  # node_out_feats
            layer.attn_edg.in_features,  # edge_feats
            layer.dropout.p,
            layer.act
        )
        # Copy learned parameters to new_layer
        new_layer.load_state_dict(layer.state_dict())
        model.pagtn.model.model[i] = new_layer
    return model

def plot_pagtn_attention_2d(
    mol: Chem.Mol,
    attn_matrix: np.ndarray,
    bond_threshold: float = 0.0,
    max_edges: int = None,
    cmap_name: str = "viridis",
    figsize=(6, 6),
    title="PAGTN Attention",
    filename="pagtn_attention.png"
):
    """
    Given an RDKit Mol (with 2D conformer) and a (num_nodes x num_nodes) attention matrix,
    draw the molecule in 2D with lines between each pair of atoms (i,j).
    
    - True chemical bonds are drawn as solid lines.
    - Non-bond edges are drawn as dashed lines.
    - Line color is mapped to the attention value in `attn_matrix[i, j]`.
    - Optionally skip edges below a threshold or keep only top-K edges by attention.
    
    Parameters
    ----------
    mol : RDKit Mol
        Molecule with 2D coordinates (computed beforehand or inline).
    attn_matrix : np.ndarray
        (num_nodes, num_nodes) matrix of attention scores, e.g. from averaging heads.
    bond_threshold : float
        Skip edges whose attention < bond_threshold (use 0 to keep all).
    max_edges : int
        If not None, will keep only the top `max_edges` edges by attention.  
        (Applied after thresholding; can help reduce clutter.)
    cmap_name : str
        Name of a matplotlib colormap for coloring edges by attention.
    figsize : tuple
        Size of the matplotlib figure.
    title : str
        Figure title.
    """
    num_nodes = mol.GetNumAtoms()
    if attn_matrix.shape != (num_nodes, num_nodes):
        raise ValueError(f"attn_matrix should be {num_nodes}x{num_nodes} but got {attn_matrix.shape}")

    # 1) If we do not have 2D coords, compute them
    if not mol.GetNumConformers():
        AllChem.Compute2DCoords(mol)

    # Extract 2D coordinates
    conf = mol.GetConformer()
    coords = []
    for i in range(num_nodes):
        pos = conf.GetAtomPosition(i)
        coords.append((pos.x, pos.y))
    coords = np.array(coords, dtype=float)

    # Flatten the upper triangle or the entire matrix (since it's a complete graph).
    # We'll build a list of edges: (i, j, attention).
    # We might keep i < j to avoid double-drawing lines if you consider i->j same as j->i.
    # But if your model's attention is directed, you might keep them all.
    edges = []
    for i in range(num_nodes):
        for j in range(num_nodes):
            # If you want to skip self-loops, do:
            # if i == j: continue
            val = attn_matrix[i, j]
            if val >= bond_threshold:
                edges.append((i, j, val))

    # Optionally keep only top-K edges by attention
    if max_edges is not None and len(edges) > max_edges:
        # Sort edges by attention descending
        edges.sort(key=lambda x: x[2], reverse=True)
        edges = edges[:max_edges]

    # 2) Identify real bonds from RDKit so we can draw them with a solid line
    bond_tuples = set()
    for bond in mol.GetBonds():
        a1 = bond.GetBeginAtomIdx()
        a2 = bond.GetEndAtomIdx()
        # To handle i->j vs. j->i, store both directions
        bond_tuples.add((a1, a2))
        bond_tuples.add((a2, a1))

    # 3) Create a figure
    fig, ax = plt.subplots(figsize=figsize)

    # 4) We will color edges by attention using a colormap
    vmin = min([e[2] for e in edges]) if edges else 0.0
    vmax = max([e[2] for e in edges]) if edges else 1.0
    norm = plt.Normalize(vmin, vmax)
    cmap = plt.get_cmap(cmap_name)

    # 5) Draw edges
    for (i, j, val) in edges:
        (x1, y1) = coords[i]
        (x2, y2) = coords[j]

        # Choose solid or dashed line
        if (i, j) in bond_tuples:
            style = "solid"
        else:
            style = "dashed"

        # Map attention to color
        c = cmap(norm(val))

        ax.plot(
            [x1, x2],
            [y1, y2],
            linestyle=style,
            color=c,
            linewidth=2.0,
            alpha=0.8
        )

    # 6) Draw atom positions (scatter) and labels
    ax.scatter(coords[:, 0], coords[:, 1], s=100, edgecolors="k", zorder=2)
    for i, (x, y) in enumerate(coords):
        atom_symbol = mol.GetAtomWithIdx(i).GetSymbol()
        ax.text(x, y, atom_symbol+str(i), fontsize=10, #* font size
                ha="center", va="center", color="white")

    # 7) Add colorbar for attention
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])  # Only needed for older MPL versions
    cb = plt.colorbar(sm, ax=ax)
    cb.set_label("Attention")

    ax.set_aspect("equal", "datalim")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

def visualize_pagtn_attn_maps(
    model,
    smiles_str: str,
    device: str = "cpu",
    figsize=(14, 8),
    cmap="viridis",
    filename="pagtn_attention_maps.png",
    bond_threshold: float = 0.0
):
    """
    Visualize the PAGTN attention scores (node x node) for each layer in `model`
    on a single molecule SMILES. We assume:
      - `model` has already had its PAGTN layers replaced by a subclass that
        stores layer_attention in `.layer_attention` after forward().
      - The model has multiple layers, each returning shape (num_edges, num_heads, 1).
      - The graph is a complete graph with self-loops, so num_edges = num_nodes^2.
      - We'll average across heads to get a (num_nodes x num_nodes) matrix.
    
    Parameters
    ----------
    model : nn.Module
        Your trained PAGTNLightning model with attention injection.
    smiles_str : str
        The SMILES string for which to visualize attention.
    device : str
        "cpu" or "cuda".
    figsize : tuple
        Size of the matplotlib figure.
    cmap : str
        Colormap for the heatmaps.
    """

    model.eval()
    model.to(device)

    # 1) Convert the SMILES to an RDKit Mol to get atom info
    mol = Chem.MolFromSmiles(smiles_str)
    if mol is None:
        print(f"Could not parse SMILES: {smiles_str}")
        return
    # Canonicalize atom order like that of DGL
    new_order = rdmolfiles.CanonicalRankAtoms(mol)
    mol = rdmolops.RenumberAtoms(mol, new_order)
    
    # Collect basic info: atom labels

    atom_labels = []
    for i, atom in enumerate(mol.GetAtoms()):
        # For annotation, you can use e.g. symbol+index
        atom_symbol = atom.GetSymbol()
        atom_labels.append(f"{atom_symbol}{i}")
    num_nodes = mol.GetNumAtoms()

    atom_featurizer = PAGTNAtomFeaturizer(atom_data_field='x')
    edge_featurizer = PAGTNEdgeFeaturizer(bond_data_field='edge_attr', max_length=5)

    g = smiles_to_complete_graph(
        smiles=smiles_str,
        add_self_loop=True,
        node_featurizer=atom_featurizer,
        edge_featurizer=edge_featurizer
    )
    g = g.to(device)

    # Node & edge features
    node_feats = g.ndata['x']
    edge_feats = g.edata['edge_attr']

    # 3) Run a forward pass so each PAGTN layer records attention in .layer_attention
    with torch.no_grad():
        _ = model.pagtn.model(g, node_feats, edge_feats)

    # 4) We'll gather attention for each layer in model.pagtn.model.model
    layers = model.pagtn.model.model  # list of PAGTNLayerWithAttn
    num_layers = len(layers)

    # 5) Prepare a figure with subplots, one for each layer
    #    (here we do 2 rows x 3 cols if you have 6 layers)
    nrow = int(np.ceil(num_layers / 3))
    ncol = min(num_layers, 3)
    fig, axes = plt.subplots(nrow, ncol, figsize=figsize)

    # If we have only 1 row/col, axes might not be an array. Make it always a 2D array of axes.
    axes = np.array(axes).reshape(nrow, ncol)

    # Gather the edge ordering (which edge corresponds to src->dst?)
    # By default, DGL might store edges in some order, so we'll explicitly
    # get them in “eid” order to index the attention array consistently.
    src_nodes, dst_nodes = g.edges(order='eid')
    src_nodes = src_nodes.cpu().numpy()
    dst_nodes = dst_nodes.cpu().numpy()

    for layer_idx, layer in enumerate(layers):
        row, col = divmod(layer_idx, ncol)

        # (num_edges, num_heads, 1)
        attn_raw = layer.layer_attention  # already detached+cpu in your subclass
        attn_raw = attn_raw.squeeze(-1).cpu().numpy()  # shape: (num_edges, num_heads)

        # 6) Reshape into (num_nodes, num_nodes, num_heads)
        # Initialize
        attn_mat = np.zeros((num_nodes, num_nodes, attn_raw.shape[1]), dtype=np.float32)
        for e_i in range(len(src_nodes)):
            s_i = src_nodes[e_i]
            d_i = dst_nodes[e_i]
            attn_mat[s_i, d_i, :] = attn_raw[e_i, :]  # fill all heads

        # 7) Average across heads => (num_nodes, num_nodes)
        attn_avg = attn_mat.mean(axis=-1)

        # 8) Plot as a heatmap
        ax = axes[row, col]
        im = ax.imshow(attn_avg, cmap=cmap, aspect='equal')

        # Optionally add x/y tick labels for the atoms
        ax.set_xticks(range(num_nodes))
        ax.set_yticks(range(num_nodes))
        ax.set_xticklabels(atom_labels, rotation=90)
        ax.set_yticklabels(atom_labels)

        ax.set_title(f"Layer {layer_idx + 1} Attention")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Hide any unused subplot axes if num_layers < nrow*ncol
    for l in range(layer_idx+1, nrow*ncol):
        row, col = divmod(l, ncol)
        axes[row, col].axis("off")

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    
    first_layer = model.pagtn.model.model[0] 
    attn_raw = first_layer.layer_attention.squeeze(-1).cpu().numpy()  # (num_edges, num_heads)
    
    # Rebuild to (num_nodes, num_nodes, num_heads)
    attn_mat_3d = np.zeros((num_nodes, num_nodes, attn_raw.shape[1]))
    for e_i, (s_i, d_i) in enumerate(zip(src_nodes, dst_nodes)):
        attn_mat_3d[s_i, d_i, :] = attn_raw[e_i]

    # Average over heads
    attn_mat_2d = attn_mat_3d.mean(axis=-1)  # shape (num_nodes, num_nodes)

    plot_pagtn_attention_2d(
        mol, 
        attn_mat_2d,
        bond_threshold=bond_threshold,   
        max_edges=100,         # or None
        cmap_name="viridis",
        figsize=(6,6),
        title="First Layer Attention",
        filename=f'{os.path.splitext(filename)[0]}_molecule.png'
    )


########################################
# 4. Integrated Gradients (Optional, requires Captum)
########################################

def model_forward_wrapper(model, batch_graph):
    """
    A simple wrapper that returns the predicted scalar for a single-task model.
    We assume batch size = 1 for demonstration of per-molecule IG.
    If you want to do IG on a batch, you'll need to adapt it carefully.
    """
    node_feats = batch_graph.ndata['x']
    edge_feats = batch_graph.edata['edge_attr']
    pred = model(batch_graph).flatten()  # shape (B,) -> we expect B=1
    return pred

def compute_integrated_gradients(model, smiles_str, baseline="zeros", device="cpu"):
    """
    Computes IG for a single molecule. For simplicity, we do the IG on the node features only.
    We'll skip edge features or combine them similarly. 
    Returns an array of shape (num_atoms,) as an aggregated measure.
    """
    atom_featurizer = PAGTNAtomFeaturizer(atom_data_field='x')
    edge_featurizer = PAGTNEdgeFeaturizer(bond_data_field='edge_attr', max_length=5)
    g = smiles_to_complete_graph(
        smiles_str,
        add_self_loop=True,
        node_featurizer=atom_featurizer,
        edge_featurizer=edge_featurizer
    )
    g = g.to(device)
    
    # Prepare a baseline for node features
    node_feats = g.ndata['x']
    if baseline == "zeros":
        baseline_feats = torch.zeros_like(node_feats).to(device)
    else:
        # Or some other reference
        baseline_feats = torch.zeros_like(node_feats).to(device)
    
    # We do a small function to set node_feats as a "requires_grad" tensor
    node_feats.requires_grad = True
    
    def forward_func(x):
        # We'll reconstruct the graph with new ndata
        g.ndata['x'] = x
        return model_forward_wrapper(model, g)
    
    ig = IntegratedGradients(forward_func)
    # The attributions shape will be the same as node_feats
    attr = ig.attribute(node_feats.unsqueeze(0),  # shape (1, V, feats)
                        baselines=baseline_feats.unsqueeze(0))
    # We'll reduce across feature dimension:
    attr_agg = attr.squeeze(0).norm(dim=1)  # shape (V,)
    return g, attr_agg.detach().cpu().numpy()

def visualize_ig_on_mol(smiles_str, node_importances):
    """
    Overlays the integrated gradients importances on atoms using RDKit,
    coloring or highlighting the top important atoms.
    """
    mol = Chem.MolFromSmiles(smiles_str)
    if mol is None:
        print(f"Could not parse SMILES: {smiles_str}")
        return
    
    # If node_importances is shape (num_atoms, ), we rank them
    top_atom_indices = np.argsort(-node_importances)  # descending
    top_atoms = set(top_atom_indices[:5])  # pick top 5 for highlight
    
    # Prepare RDKit highlight
    atom_colors = {}
    norm_importances = (node_importances - node_importances.min()) / \
                        (node_importances.max() - node_importances.min() + 1e-9)
    
    for i in range(mol.GetNumAtoms()):
        # Color scale from blue (low) to red (high)
        imp_val = norm_importances[i]
        # simple colormap
        color = (float(imp_val), 0.2, float(1.0 - imp_val))
        atom_colors[i] = color
    
    drawer = rdMolDraw2D.MolDraw2DCairo(300,300)
    drawer.drawOptions().useBWAtomPalette()
    drawer.DrawMolecule(
        mol,
        highlightAtoms=list(range(mol.GetNumAtoms())),
        highlightAtomColors=atom_colors
    )
    drawer.FinishDrawing()
    png_data = drawer.GetDrawingText()
    
    with open("ig_example.png", "wb") as f:
        f.write(png_data)
    print("Wrote ig_example.png")

########################################
# 5. Example Usage / Main
########################################

if __name__ == "__main__":
    seed_everything(42)

    # -------------------
    # Adjust your paths:
    # -------------------
    best_model_path = "wandb_log/GCRI-PAGTN/6o5qiuwn/checkpoints/epoch=663-step=47144.ckpt"
    csv_path = "data/NP-KV-ISO-G-C-P-TRAIN.csv"
    featurized_dir = "data/featurized/NP-KV-ISO-G-C-P-TRAIN"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # -------------------
    # Load model & data
    # -------------------
    model = load_trained_model(best_model_path, device=device)
    # data_module = load_data_module(
    #     csv_path=csv_path,
    #     batch_size=128,
    #     use_featurized=True,     # or False, as appropriate
    #     featurized_dir=featurized_dir
    # )

    # # ----------------------------------
    # # 5.1 Embedding Space Visualization
    # # ----------------------------------
    # train_loader = data_module.train_dataloader()
    # val_loader   = data_module.val_dataloader()


    # # Extract embeddings from the training set (with group info)
    # embeddings, labels, groups = extract_graph_embeddings_with_groups(model, train_loader, device=device)
    
    # # Plot 2D embedding colored by group.
    # plot_embeddings_by_group(embeddings, groups, method="pca", filename="temp/NPKV_embedding_by_group_2D_PCA.png", save_reduced=True)
    # plot_embeddings_by_group(embeddings, groups, method="tsne", filename="temp/NPKV_embedding_by_group_2D_TSNE50.png", save_reduced=True)
    # plot_embeddings_by_group(embeddings, groups, method="umap", filename="temp/NPKV_embedding_by_group_2D_UMAP.png", save_reduced=True)
    
    # # Plot 3D embedding colored by group.
    # plot_embeddings_3d_by_group(embeddings, groups, method="pca", filename="temp/NPKV_embedding_by_group_3D_PCA.png", save_reduced=True)
    # plot_embeddings_3d_by_group(embeddings, groups, method="tsne", filename="temp/NPKV_embedding_by_group_3D_TSNE50.png", save_reduced=True)
    # plot_embeddings_3d_by_group(embeddings, groups, method="umap", filename="temp/NPKV_embedding_by_group_3D_UMAP.png", save_reduced=True)

    # ----------------------------------
    # 5.2 Attention Extraction
    # ----------------------------------
    #  - patch the model with attention layers
    model = inject_attn_layers(model)
    model.to(device)
    
    # pick a molecule from your dataset or define a new SMILES
    example_smiles = "CCOC1OCCCC1Cl"  
    visualize_pagtn_attn_maps(model, example_smiles, bond_threshold=0.1, device=device, filename=f"view/attn_map/{example_smiles}_attention.png")

    # # ----------------------------------
    # # 5.3 Integrated Gradients
    # # ----------------------------------
    # example_smiles = "CCOC(=O)C1=CC=CC=C1"
    # g_ig, ig_attr = compute_integrated_gradients(model, example_smiles, device=device)
    # visualize_ig_on_mol(example_smiles, ig_attr)

