import torch
import sys
import os

# Ensure we can import from src if running as script (though usually we run from root)
sys.path.append(os.path.join(os.path.dirname(__file__), '../../'))

from src.utils.checkpoint import load_checkpoint
from src.models.ecapa_tdnn import ECAPA_TDNN_GLOB_c512

def load_model(model_path):
    model = ECAPA_TDNN_GLOB_c512(feat_dim=80,
                             embed_dim=192,
                             pooling_func='ASTP')
    model.eval()
    # Check if model path exists
    if not os.path.exists(model_path):
        # Try finding it in root if we are deep
        root_path = os.path.join(os.path.dirname(__file__), '../../', model_path)
        if os.path.exists(root_path):
            model_path = root_path
            
    load_checkpoint(model, model_path)
    model.cpu()
    return model
