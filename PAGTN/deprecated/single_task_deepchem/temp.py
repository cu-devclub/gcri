from rdkit import Chem
from dgllife.utils import PAGTNAtomFeaturizer, PAGTNEdgeFeaturizer, smiles_to_complete_graph

atom_featurizer = PAGTNAtomFeaturizer()
edge_featurizer = PAGTNEdgeFeaturizer()
g = smiles_to_complete_graph(smiles='C1=CC=CC=C1',node_featurizer=atom_featurizer,edge_featurizer=edge_featurizer, add_self_loop=True)
print(g)
