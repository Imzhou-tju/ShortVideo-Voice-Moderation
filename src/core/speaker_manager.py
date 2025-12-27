import os
import pickle
import numpy as np,numpy
from tqdm import tqdm
import torch
import torch.nn.functional as F

from src.core.dataset import dataloader
from src.models.model_loader import load_model

def extract_embedding(model, dataloader, mode, output_dir="."):
    embeddings = dict()
    # Ensure model is on correct device if needed, but here we assume cpu or handled outside
    
    for g_num, (data, labels, wav_path) in tqdm(enumerate(dataloader), total=len(dataloader)):
        with torch.no_grad():
            speaker_embedding = model(data)
        embeddings[wav_path] = speaker_embedding

    # Save logic could be here or outside. 
    # Original code saved it here.
    # npy_path = os.path.join(output_dir, mode + "_embeddings.npy")
    # numpy.save(npy_path, embeddings)
    
    # Optional pickle save
    # with open(os.path.join(output_dir, mode + "_embeddings.pkl"), "wb") as f:
    #     pickle.dump(embeddings, f)
    
    return embeddings

def re_spk2utt(embedding_dict):
    spk2utt = {}
    for key, embedding in embedding_dict.items():
        # Assuming key format is compatible or needs parsing
        spk_id = key.split("/")[-1] # Simple parse, might need adjustment based on data
        if spk_id in spk2utt:
            spk2utt[spk_id].append(embedding)
        else:
            spk2utt[spk_id] = [embedding]
    return spk2utt

def re_embedding_avg(spk2utt):
    emb_avg = {}
    for spk, utts in spk2utt.items():
        if len(utts) > 0:
            average_value = sum(utts) / len(utts)
            emb_avg[spk] = average_value
    return emb_avg

def select(origin_embeddings, enroll_embeddings, threshold):
    delete_ids = []
    origin_spk2utt = re_spk2utt(origin_embeddings)
    enroll_spk2utt = re_spk2utt(enroll_embeddings)

    origin_emb_avg = re_embedding_avg(origin_spk2utt)
    enroll_emb_avg = re_embedding_avg(enroll_spk2utt)

    for origin_key, origin_embedding in origin_emb_avg.items():
        for enroll_key, enroll_embedding in enroll_emb_avg.items():
            # Ensure dimensions match
            if origin_embedding.dim() == 1: origin_embedding = origin_embedding.unsqueeze(0)
            if enroll_embedding.dim() == 1: enroll_embedding = enroll_embedding.unsqueeze(0)
            
            score = F.cosine_similarity(origin_embedding, enroll_embedding, dim=1)
            if score > threshold:
                delete_ids.append(origin_key)
                break

    return delete_ids

def delete_speaker_in_enroll(threshold=0.5, data_path="/data/xxyy/dataset/JukeBox_FULL/", model_path=os.path.join(os.path.dirname(__file__), "../models/spk_model.pt"), origin_data=None, enroll_data=None):
    # This function orchestrates the process
    
    # We might need to adjust paths for CSVs since we are in src/core
    # Assuming execution from root
    
    # Use provided data lists or fall back to csv (legacy support if needed, but we aim to remove)
    origin_source = origin_data if origin_data is not None else "origin.csv"
    enroll_source = enroll_data if enroll_data is not None else "enroll.csv"
    
    origin_loader = dataloader(data_source=origin_source, data_path=data_path, num_frames=400)
    enroll_loader = dataloader(data_source=enroll_source, data_path=data_path, num_frames=400)

    asv_model = load_model(model_path)
    asv_model = asv_model.eval()

    origin_embedding_file = "origin_embeddings.npy"
    if os.path.exists(origin_embedding_file):
        origin_embedding = numpy.load(origin_embedding_file, allow_pickle=True).item()
        origin_embedding = {k: v for k, v in origin_embedding.items()}
    else:
        origin_embedding = extract_embedding(asv_model, origin_loader, mode="origin")

    enroll_embedding_file = "enroll_embeddings.npy"
    if os.path.exists(enroll_embedding_file):
        enroll_data = numpy.load(enroll_embedding_file, allow_pickle=True).item()
        enroll_embedding = {k: v for k, v in enroll_data.items()}
    else:
        enroll_embedding = extract_embedding(asv_model, enroll_loader, mode="enroll")

    delete_speaker_ids = select(origin_embedding, enroll_embedding, threshold=threshold)
    return delete_speaker_ids
